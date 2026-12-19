//! Pure-Rust GPU compute backend built on `wgpu` + WGSL shaders.
//!
//! Weights are dequantized to f32 once at load time and kept in GPU storage
//! buffers. Each token performs the whole transformer forward pass on the GPU:
//! embedding lookup -> per-layer RMSNorm/QKV projections/RoPE/KV store/
//! attention/FFN/residuals -> output norm + vocabulary projection. Only the
//! final logits are copied back to the CPU for sampling.
//!
//! The backend supports dense architectures (`llama`, `mistral`, `qwen2`,
//! `qwen3`); MoE models currently stay on the CPU backend.

use std::collections::HashMap;
use std::sync::{mpsc, Arc};

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgufFile;
use wgpu::util::DeviceExt;

use crate::config::ModelConfig;
use crate::forward::build_rope_freqs;
use crate::weights::{layer_flags, load_optional_vector, load_vector, validate_model};
use crate::EngineError;

const WG: usize = 256;
const NO_BIAS: u32 = u32::MAX;

#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ForwardState {
    pos: u32,
    token: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    bias_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    n: u32,
    in_off: u32,
    out_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    q_off: u32,
    k_off: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    freq_off: u32,
    attn_factor: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvParams {
    k_in: u32,
    v_in: u32,
    k_base: u32,
    v_base: u32,
    k_dim: u32,
    v_dim: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnScoresParams {
    q_off: u32,
    scores_off: u32,
    head_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    score_stride: u32,
    scale: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnOutParams {
    scores_off: u32,
    out_off: u32,
    head_dim: u32,
    group_size: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    n: u32,
    a_off: u32,
    b_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedParams {
    n_embd: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
    _p4: u32,
    _p5: u32,
}

#[derive(Clone, Copy)]
enum StepKind {
    Matvec { gx: u32, gy: u32 },
    RmsNorm { gx: u32 },
    Embed { gx: u32 },
    Rope { gx: u32 },
    Kv { gx: u32 },
    AttnScores { gx: u32 },
    AttnOut { gx: u32 },
    Silu { gx: u32 },
    ResAdd { gx: u32 },
}

struct Step {
    kind: StepKind,
    bg: wgpu::BindGroup,
}

struct Pipelines {
    matvec: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    kv: wgpu::ComputePipeline,
    attn_scores: wgpu::ComputePipeline,
    attn_out: wgpu::ComputePipeline,
    silu: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    embed: wgpu::ComputePipeline,
}

#[derive(Clone, Copy)]
struct ActLayout {
    x: u32,
    norm: u32,
    q: u32,
    k: u32,
    v: u32,
    attn: u32,
    attn_out: u32,
    ffn_gate: u32,
    ffn_up: u32,
    ffn_act: u32,
    ffn_out: u32,
    logits: u32,
    scores: u32,
}

/// Shared immutable GPU resources for one loaded model (weights, pipelines, 1-D vectors).
pub(crate) struct GpuShared {
    device: wgpu::Device,
    queue: wgpu::Queue,
    cfg: ModelConfig,
    capacity: usize,
    adapter_label: String,
    _bgl: wgpu::BindGroupLayout,
    _layout: wgpu::PipelineLayout,
    pipelines: Pipelines,
    aux: wgpu::Buffer,
    dummy_weight: wgpu::Buffer,
    weights: Vec<wgpu::Buffer>,
    weight_index: HashMap<String, usize>,
    layer_aux: Vec<LayerAux>,
    embed_idx: usize,
    output_idx: usize,
    output_norm: u32,
    rope_freq_off: u32,
    rope_attn_factor: f32,
    act_layout: ActLayout,
    act_bytes: u64,
    kv_floats: usize,
    kv_bytes: u64,
    k_layer: usize,
    v_layer: usize,
    staging_size: u64,
}

/// Per-sequence GPU state: KV cache, activation scratch, uniform state and bind groups.
pub struct GpuRunner {
    shared: Arc<GpuShared>,
    act: wgpu::Buffer,
    _kv: wgpu::Buffer,
    pos: usize,
    state_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    _params: Vec<wgpu::Buffer>,
    embed_step: Step,
    layer_steps: Vec<Vec<Step>>,
    out_steps: Vec<Step>,
    logits_cpu: Vec<f32>,
    kv_floats: usize,
}

struct Builder<'a> {
    device: &'a wgpu::Device,
    bgl: &'a wgpu::BindGroupLayout,
    act: &'a wgpu::Buffer,
    aux: &'a wgpu::Buffer,
    state: &'a wgpu::Buffer,
    kv: &'a wgpu::Buffer,
    params: Vec<wgpu::Buffer>,
}

impl Builder<'_> {
    fn push<T: Pod>(&mut self, kind: StepKind, params: T, weight: &wgpu::Buffer) -> Step {
        let pbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("loki-gpu-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-gpu-op"),
            layout: self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.act.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.aux.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: weight.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.kv.as_entire_binding(),
                },
            ],
        });
        self.params.push(pbuf);
        Step { kind, bg }
    }
}

fn div_ceil(n: usize, d: usize) -> u32 {
    n.div_ceil(d) as u32
}

fn create_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    })
}

/// Enumerate non-CPU graphics adapters visible to wgpu.
pub fn list_adapters() -> Vec<GpuAdapterInfo> {
    let instance = create_instance();
    instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .filter_map(|a| {
            let info = a.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return None;
            }
            Some(GpuAdapterInfo {
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
                vendor: info.vendor,
                device: info.device,
                driver: info.driver,
                driver_info: info.driver_info,
            })
        })
        .collect()
}

fn pick_adapter() -> Result<(wgpu::Adapter, GpuAdapterInfo), String> {
    let instance = create_instance();
    let mut adapters: Vec<(wgpu::Adapter, GpuAdapterInfo)> = instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .filter_map(|a| {
            let info = a.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return None;
            }
            Some((
                a,
                GpuAdapterInfo {
                    name: info.name,
                    backend: format!("{:?}", info.backend),
                    device_type: format!("{:?}", info.device_type),
                    vendor: info.vendor,
                    device: info.device,
                    driver: info.driver,
                    driver_info: info.driver_info,
                },
            ))
        })
        .collect();
    if let Ok(filter) = std::env::var("LOKI_GPU_ADAPTER") {
        let needle = filter.trim().to_ascii_lowercase();
        if !needle.is_empty() {
            adapters.retain(|(_, info)| info.name.to_ascii_lowercase().contains(&needle));
        }
    }
    adapters.sort_by_key(|(a, info)| {
        let dt = match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 3,
            wgpu::DeviceType::IntegratedGpu => 2,
            wgpu::DeviceType::VirtualGpu => 1,
            _ => 0,
        };
        let backend_bonus = if info.backend == "Vulkan" { 1 } else { 0 };
        (dt, backend_bonus)
    });
    adapters.pop().ok_or_else(|| {
        "no suitable GPU adapter found (set LOKI_GPU_ADAPTER to choose one)".to_string()
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    label: &str,
    source: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: "main",
        compilation_options: Default::default(),
    })
}

fn push_aux(aux: &mut Vec<f32>, values: &[f32]) -> u32 {
    let off = aux.len() as u32;
    aux.extend_from_slice(values);
    off
}

struct LayerAux {
    attn_norm: u32,
    ffn_norm: u32,
    q_bias: Option<u32>,
    k_bias: Option<u32>,
    v_bias: Option<u32>,
    o_bias: Option<u32>,
    q_norm: Option<u32>,
    k_norm: Option<u32>,
}

fn load_optional_aux(
    gguf: &GgufFile,
    aux: &mut Vec<f32>,
    name: &str,
    len: usize,
    present: bool,
) -> Result<Option<u32>, String> {
    let value = load_optional_vector(gguf, name, len, present).map_err(|e| e.to_string())?;
    Ok(value.map(|v| push_aux(aux, &v)))
}

impl GpuShared {
    /// Create the shared GPU context, upload all weights once, and compile pipelines.
    fn new(gguf: &GgufFile, cfg: ModelConfig, capacity: usize) -> Result<Self, String> {
        if cfg.is_moe() {
            return Err("MoE architectures are not supported by the GPU backend yet".to_string());
        }
        if capacity == 0 {
            return Err("KV cache capacity must be positive".to_string());
        }
        validate_model(gguf, &cfg).map_err(|e| e.to_string())?;

        let (adapter, adapter_info) = pick_adapter()?;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("loki-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
            },
            None,
        ))
        .map_err(|e| format!("request_device failed on {}: {e}", adapter_info.name))?;
        let max_buffer = device.limits().max_buffer_size;
        let max_binding = device.limits().max_storage_buffer_binding_size as u64;
        let adapter_label = format!(
            "{} ({}, {})",
            adapter_info.name, adapter_info.backend, adapter_info.device_type
        );

        // Bind group layout shared by every compute pass.
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-gpu-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-gpu-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipelines = Pipelines {
            matvec: make_pipeline(
                &device,
                &layout,
                "loki-matvec",
                include_str!("shaders/matvec.wgsl"),
            ),
            rmsnorm: make_pipeline(
                &device,
                &layout,
                "loki-rmsnorm",
                include_str!("shaders/rmsnorm.wgsl"),
            ),
            rope: make_pipeline(
                &device,
                &layout,
                "loki-rope",
                include_str!("shaders/rope.wgsl"),
            ),
            kv: make_pipeline(
                &device,
                &layout,
                "loki-kv",
                include_str!("shaders/kv_store.wgsl"),
            ),
            attn_scores: make_pipeline(
                &device,
                &layout,
                "loki-attn-scores",
                include_str!("shaders/attn_scores.wgsl"),
            ),
            attn_out: make_pipeline(
                &device,
                &layout,
                "loki-attn-out",
                include_str!("shaders/attn_out.wgsl"),
            ),
            silu: make_pipeline(
                &device,
                &layout,
                "loki-silu-mul",
                include_str!("shaders/silu_mul.wgsl"),
            ),
            residual: make_pipeline(
                &device,
                &layout,
                "loki-residual",
                include_str!("shaders/residual_add.wgsl"),
            ),
            embed: make_pipeline(
                &device,
                &layout,
                "loki-embed",
                include_str!("shaders/embed.wgsl"),
            ),
        };

        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff;
        let n_layer = cfg.n_layer;
        let vocab = cfg.n_vocab;
        let n_head = cfg.n_head;

        // --- 1-D helper vectors in `aux` ---
        let mut aux: Vec<f32> = Vec::new();
        let mut layer_aux: Vec<LayerAux> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let flags = layer_flags(gguf, l, &cfg);
            let attn_norm = push_aux(
                &mut aux,
                &load_vector(gguf, &p("attn_norm.weight"), e).map_err(|e| e.to_string())?,
            );
            let ffn_norm = push_aux(
                &mut aux,
                &load_vector(gguf, &p("ffn_norm.weight"), e).map_err(|e| e.to_string())?,
            );
            let q_bias = load_optional_aux(gguf, &mut aux, &p("attn_q.bias"), q_dim, flags.q_bias)?;
            let k_bias =
                load_optional_aux(gguf, &mut aux, &p("attn_k.bias"), kv_dim, flags.k_bias)?;
            let v_bias = load_optional_aux(gguf, &mut aux, &p("attn_v.bias"), v_dim, flags.v_bias)?;
            let o_bias =
                load_optional_aux(gguf, &mut aux, &p("attn_output.bias"), e, flags.o_bias)?;
            let q_norm = load_optional_aux(
                gguf,
                &mut aux,
                &p("attn_q_norm.weight"),
                cfg.key_len,
                flags.q_norm,
            )?;
            let k_norm = load_optional_aux(
                gguf,
                &mut aux,
                &p("attn_k_norm.weight"),
                cfg.key_len,
                flags.k_norm,
            )?;
            layer_aux.push(LayerAux {
                attn_norm,
                ffn_norm,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                q_norm,
                k_norm,
            });
        }
        let output_norm = push_aux(
            &mut aux,
            &load_vector(gguf, "output_norm.weight", e).map_err(|e| e.to_string())?,
        );
        let (rope_freqs, rope_attn_factor) = build_rope_freqs(&cfg);
        let rope_freq_off = push_aux(&mut aux, &rope_freqs);

        // --- Weight matrices: dequantize once to f32 and upload ---
        let mut weight_names: Vec<String> = vec!["token_embd.weight".to_string()];
        let has_output = gguf.tensor("output.weight").is_some();
        if has_output {
            weight_names.push("output.weight".to_string());
        }
        for l in 0..n_layer {
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                weight_names.push(format!("blk.{l}.{suffix}"));
            }
        }
        let mut weight_buffers: Vec<wgpu::Buffer> = Vec::with_capacity(weight_names.len());
        let mut weight_index: HashMap<String, usize> = HashMap::with_capacity(weight_names.len());
        for name in &weight_names {
            let values = gguf
                .tensor_f32(name)
                .map_err(|e| format!("failed to dequantize '{name}' for GPU upload: {e}"))?;
            let bytes = (values.len() as u64)
                .checked_mul(4)
                .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
            if bytes > max_buffer || bytes > max_binding {
                return Err(format!(
                    "tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                    bytes / (1024 * 1024),
                    max_binding / (1024 * 1024),
                    max_buffer / (1024 * 1024)
                ));
            }
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::cast_slice(&values),
                usage: wgpu::BufferUsages::STORAGE,
            });
            weight_index.insert(name.clone(), weight_buffers.len());
            weight_buffers.push(buf);
        }
        let embed_idx = weight_index["token_embd.weight"];
        let output_idx = if has_output {
            weight_index["output.weight"]
        } else {
            embed_idx
        };

        // --- Activation scratch layout ---
        let mut total_floats: usize = 0;
        let mut alloc = |n: usize| -> Result<u32, String> {
            let off = total_floats;
            total_floats = total_floats
                .checked_add(n)
                .ok_or_else(|| "activation scratch size overflow".to_string())?;
            if total_floats > u32::MAX as usize {
                return Err("activation scratch exceeds 2^32 floats".to_string());
            }
            Ok(off as u32)
        };
        let scores_len = n_head
            .checked_mul(capacity)
            .ok_or_else(|| "attention score buffer overflow".to_string())?;
        let act_layout = ActLayout {
            x: alloc(e)?,
            norm: alloc(e)?,
            q: alloc(q_dim)?,
            k: alloc(kv_dim)?,
            v: alloc(v_dim)?,
            attn: alloc(o_dim)?,
            attn_out: alloc(e)?,
            ffn_gate: alloc(ff)?,
            ffn_up: alloc(ff)?,
            ffn_act: alloc(ff)?,
            ffn_out: alloc(e)?,
            logits: alloc(vocab)?,
            scores: alloc(scores_len)?,
        };
        let act_bytes = (total_floats as u64)
            .checked_mul(4)
            .ok_or_else(|| "activation buffer size overflow".to_string())?;
        if act_bytes > max_buffer || act_bytes > max_binding {
            return Err(format!(
                "activation scratch needs {} MiB, above GPU limits",
                act_bytes / (1024 * 1024)
            ));
        }
        let aux_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-aux"),
            contents: bytemuck::cast_slice(&aux),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_weight = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-dummy-weight"),
            contents: bytemuck::bytes_of(&[0f32; 4]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let k_layer = capacity
            .checked_mul(kv_dim)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let v_layer = capacity
            .checked_mul(v_dim)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        let kv_floats = n_layer
            .checked_mul(k_layer + v_layer)
            .ok_or_else(|| "KV cache size overflow".to_string())?;
        // KV values are stored as packed f16 pairs (2 bytes per value).
        let kv_bytes = (kv_floats as u64)
            .checked_mul(2)
            .ok_or_else(|| "KV cache byte size overflow".to_string())?;
        if kv_bytes > 64 * 1024 * 1024 * 1024 {
            return Err(format!(
                "GPU KV cache would need {} MiB; reduce context_size",
                kv_bytes / (1024 * 1024)
            ));
        }
        if kv_bytes > max_buffer {
            return Err(format!(
                "GPU KV cache needs {} MiB, above max buffer size {} MiB",
                kv_bytes / (1024 * 1024),
                max_buffer / (1024 * 1024)
            ));
        }
        Ok(Self {
            device,
            queue,
            cfg,
            capacity,
            adapter_label,
            _bgl: bgl,
            _layout: layout,
            pipelines,
            aux: aux_buf,
            dummy_weight,
            weights: weight_buffers,
            weight_index,
            layer_aux,
            embed_idx,
            output_idx,
            output_norm,
            rope_freq_off,
            rope_attn_factor,
            act_layout,
            act_bytes,
            kv_floats,
            kv_bytes,
            k_layer,
            v_layer,
            staging_size: {
                let staging_size = (vocab as u64) * 4;
                if staging_size > max_buffer {
                    return Err("vocabulary staging buffer exceeds GPU limit".to_string());
                }
                staging_size
            },
        })
    }

    /// Allocate a per-sequence KV cache and scratch buffers and build its bind groups.
    fn create_runner(self: &Arc<Self>) -> Result<GpuRunner, String> {
        let device = &self.device;
        let cfg = &self.cfg;
        let capacity = self.capacity;
        let act_layout = self.act_layout;
        let e = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let o_dim = cfg.o_dim();
        let ff = cfg.n_ff;
        let n_layer = cfg.n_layer;
        let vocab = cfg.n_vocab;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let k_layer = self.k_layer;
        let v_layer = self.v_layer;
        let kv_floats = self.kv_floats;
        let bgl = &self._bgl;
        let aux = &self.aux;
        let dummy_weight = &self.dummy_weight;
        let weight_buffers = &self.weights;
        let weight_index = &self.weight_index;
        let layer_aux = &self.layer_aux;
        let embed_idx = self.embed_idx;
        let output_idx = self.output_idx;
        let output_norm = self.output_norm;
        let rope_freq_off = self.rope_freq_off;
        let rope_attn_factor = self.rope_attn_factor;

        let act = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-act"),
            size: self.act_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let kv = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-kv"),
            size: self.kv_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-state"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-staging"),
            size: self.staging_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut builder = Builder {
            device,
            bgl,
            act: &act,
            aux,
            state: &state_buf,
            kv: &kv,
            params: Vec::new(),
        };
        let embed_step = builder.push(
            StepKind::Embed {
                gx: div_ceil(e, WG),
            },
            EmbedParams {
                n_embd: e as u32,
                out_off: act_layout.x,
                _p0: 0,
                _p1: 0,
                _p2: 0,
                _p3: 0,
                _p4: 0,
                _p5: 0,
            },
            &weight_buffers[embed_idx],
        );

        let kv_dim_u = kv_dim as u32;
        let v_dim_u = v_dim as u32;
        let scores_stride = capacity as u32;
        let attn_scale = 1.0 / (cfg.key_len as f32).sqrt();
        let mut layer_steps: Vec<Vec<Step>> = Vec::with_capacity(n_layer);

        for l in 0..n_layer {
            let lp = |s: &str| format!("blk.{l}.{s}.weight");
            let la = &layer_aux[l];
            let mut steps: Vec<Step> = Vec::with_capacity(20);

            // Attention RMSNorm.
            steps.push(builder.push(
                StepKind::RmsNorm { gx: 1 },
                NormParams {
                    n: e as u32,
                    in_off: act_layout.x,
                    out_off: act_layout.norm,
                    weight_off: la.attn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                dummy_weight,
            ));
            // Q, K, V projections.
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(q_dim, 1).min(65535),
                    gy: div_ceil(q_dim, 65535),
                },
                MatvecParams {
                    rows: q_dim as u32,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.q,
                    bias_off: la.q_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("attn_q")]],
            ));
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(kv_dim, 1).min(65535),
                    gy: div_ceil(kv_dim, 65535),
                },
                MatvecParams {
                    rows: kv_dim_u,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.k,
                    bias_off: la.k_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("attn_k")]],
            ));
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(v_dim, 1).min(65535),
                    gy: div_ceil(v_dim, 65535),
                },
                MatvecParams {
                    rows: v_dim_u,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.v,
                    bias_off: la.v_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("attn_v")]],
            ));
            // Optional QK RMSNorm (per head).
            if let Some(weight_off) = la.q_norm {
                steps.push(builder.push(
                    StepKind::RmsNorm { gx: n_head as u32 },
                    NormParams {
                        n: cfg.key_len as u32,
                        in_off: act_layout.q,
                        out_off: act_layout.q,
                        weight_off,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                    dummy_weight,
                ));
            }
            if let Some(weight_off) = la.k_norm {
                steps.push(builder.push(
                    StepKind::RmsNorm {
                        gx: n_head_kv as u32,
                    },
                    NormParams {
                        n: cfg.key_len as u32,
                        in_off: act_layout.k,
                        out_off: act_layout.k,
                        weight_off,
                        eps: cfg.rms_eps,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    },
                    dummy_weight,
                ));
            }
            // RoPE for Q and K.
            let rope_threads = (n_head + n_head_kv) * (cfg.rope_dim / 2);
            steps.push(builder.push(
                StepKind::Rope {
                    gx: div_ceil(rope_threads, WG),
                },
                RopeParams {
                    q_off: act_layout.q,
                    k_off: act_layout.k,
                    n_head: n_head as u32,
                    n_head_kv: n_head_kv as u32,
                    head_dim: cfg.key_len as u32,
                    rope_dim: cfg.rope_dim as u32,
                    freq_off: rope_freq_off,
                    attn_factor: rope_attn_factor,
                },
                dummy_weight,
            ));
            // Store K/V into the layer's KV slice (u32 offsets of packed f16 pairs).
            let k_base = (l * k_layer / 2) as u32;
            let v_base = ((n_layer * k_layer + l * v_layer) / 2) as u32;
            steps.push(builder.push(
                StepKind::Kv {
                    gx: div_ceil(kv_dim.max(v_dim) / 2, WG),
                },
                KvParams {
                    k_in: act_layout.k,
                    v_in: act_layout.v,
                    k_base,
                    v_base,
                    k_dim: kv_dim_u / 2,
                    v_dim: v_dim_u / 2,
                    _p0: 0,
                    _p1: 0,
                },
                dummy_weight,
            ));
            // Attention: scores/softmax then weighted V.
            steps.push(builder.push(
                StepKind::AttnScores { gx: n_head as u32 },
                AttnScoresParams {
                    q_off: act_layout.q,
                    scores_off: act_layout.scores,
                    head_dim: cfg.key_len as u32,
                    group_size: cfg.gqa_group() as u32,
                    k_base,
                    k_dim: kv_dim_u / 2,
                    score_stride: scores_stride,
                    scale: attn_scale,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                dummy_weight,
            ));
            steps.push(builder.push(
                StepKind::AttnOut { gx: n_head as u32 },
                AttnOutParams {
                    scores_off: act_layout.scores,
                    out_off: act_layout.attn,
                    head_dim: cfg.value_len as u32,
                    group_size: cfg.gqa_group() as u32,
                    v_base,
                    v_dim: v_dim_u / 2,
                    score_stride: scores_stride,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                },
                dummy_weight,
            ));
            // Output projection + residual.
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(e, 1).min(65535),
                    gy: div_ceil(e, 65535),
                },
                MatvecParams {
                    rows: e as u32,
                    cols: o_dim as u32,
                    in_off: act_layout.attn,
                    out_off: act_layout.attn_out,
                    bias_off: la.o_bias.unwrap_or(NO_BIAS),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("attn_output")]],
            ));
            steps.push(builder.push(
                StepKind::ResAdd {
                    gx: div_ceil(e, WG),
                },
                ElemParams {
                    n: e as u32,
                    a_off: act_layout.x,
                    b_off: act_layout.attn_out,
                    out_off: act_layout.x,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                dummy_weight,
            ));
            // FFN RMSNorm + SwiGLU.
            steps.push(builder.push(
                StepKind::RmsNorm { gx: 1 },
                NormParams {
                    n: e as u32,
                    in_off: act_layout.x,
                    out_off: act_layout.norm,
                    weight_off: la.ffn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                dummy_weight,
            ));
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(ff, 1).min(65535),
                    gy: div_ceil(ff, 65535),
                },
                MatvecParams {
                    rows: ff as u32,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.ffn_gate,
                    bias_off: NO_BIAS,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("ffn_gate")]],
            ));
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(ff, 1).min(65535),
                    gy: div_ceil(ff, 65535),
                },
                MatvecParams {
                    rows: ff as u32,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.ffn_up,
                    bias_off: NO_BIAS,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("ffn_up")]],
            ));
            steps.push(builder.push(
                StepKind::Silu {
                    gx: div_ceil(ff, WG),
                },
                ElemParams {
                    n: ff as u32,
                    a_off: act_layout.ffn_gate,
                    b_off: act_layout.ffn_up,
                    out_off: act_layout.ffn_act,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                dummy_weight,
            ));
            steps.push(builder.push(
                StepKind::Matvec {
                    gx: div_ceil(e, 1).min(65535),
                    gy: div_ceil(e, 65535),
                },
                MatvecParams {
                    rows: e as u32,
                    cols: ff as u32,
                    in_off: act_layout.ffn_act,
                    out_off: act_layout.ffn_out,
                    bias_off: NO_BIAS,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                },
                &weight_buffers[weight_index[&lp("ffn_down")]],
            ));
            steps.push(builder.push(
                StepKind::ResAdd {
                    gx: div_ceil(e, WG),
                },
                ElemParams {
                    n: e as u32,
                    a_off: act_layout.x,
                    b_off: act_layout.ffn_out,
                    out_off: act_layout.x,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                dummy_weight,
            ));
            layer_steps.push(steps);
        }

        // Output norm + logits projection.
        let mut out_steps = Vec::with_capacity(2);
        out_steps.push(builder.push(
            StepKind::RmsNorm { gx: 1 },
            NormParams {
                n: e as u32,
                in_off: act_layout.x,
                out_off: act_layout.norm,
                weight_off: output_norm,
                eps: cfg.rms_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
            dummy_weight,
        ));
        out_steps.push(builder.push(
            StepKind::Matvec {
                gx: div_ceil(vocab, 1).min(65535),
                gy: div_ceil(vocab, 65535),
            },
            MatvecParams {
                rows: vocab as u32,
                cols: e as u32,
                in_off: act_layout.norm,
                out_off: act_layout.logits,
                bias_off: NO_BIAS,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
            &weight_buffers[output_idx],
        ));
        let params_keepalive = builder.params;

        Ok(GpuRunner {
            shared: Arc::clone(self),
            act,
            _kv: kv,
            pos: 0,
            state_buf,
            staging,
            _params: params_keepalive,
            embed_step,
            layer_steps,
            out_steps,
            logits_cpu: Vec::new(),
            kv_floats,
        })
    }
}

impl GpuRunner {
    pub fn config(&self) -> &ModelConfig {
        &self.shared.cfg
    }

    pub fn adapter_label(&self) -> &str {
        &self.shared.adapter_label
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewind the KV position to reuse a cached prefix (`pos <= self.pos`).
    pub fn rewind(&mut self, pos: usize) {
        self.pos = pos.min(self.pos);
    }

    pub fn capacity(&self) -> usize {
        self.shared.capacity
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_floats * 2
    }

    fn encode_step(encoder: &mut wgpu::CommandEncoder, pipelines: &Pipelines, step: &Step) {
        let (pipeline, gx, gy) = match step.kind {
            StepKind::Matvec { gx, gy } => (&pipelines.matvec, gx, gy),
            StepKind::RmsNorm { gx } => (&pipelines.rmsnorm, gx, 1),
            StepKind::Embed { gx } => (&pipelines.embed, gx, 1),
            StepKind::Rope { gx } => (&pipelines.rope, gx, 1),
            StepKind::Kv { gx } => (&pipelines.kv, gx, 1),
            StepKind::AttnScores { gx } => (&pipelines.attn_scores, gx, 1),
            StepKind::AttnOut { gx } => (&pipelines.attn_out, gx, 1),
            StepKind::Silu { gx } => (&pipelines.silu, gx, 1),
            StepKind::ResAdd { gx } => (&pipelines.residual, gx, 1),
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &step.bg, &[]);
        pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
    }

    fn read_logits(&mut self) -> Result<(), EngineError> {
        let n_vocab = self.shared.cfg.n_vocab;
        let bytes = (n_vocab * 4) as u64;
        let (tx, rx) = mpsc::channel();
        self.staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        let _ = self.shared.device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|_| EngineError::Inference("GPU logits map callback dropped".into()))?;
        res.map_err(|e| EngineError::Inference(format!("GPU logits map failed: {e}")))?;
        {
            let slice = self.staging.slice(..bytes);
            let data = slice.get_mapped_range();
            let vals: &[f32] = bytemuck::cast_slice(&data[..bytes as usize]);
            self.logits_cpu.clear();
            self.logits_cpu.extend_from_slice(vals);
        }
        self.staging.unmap();
        if let Some(s) = self.shared.cfg.logit_scale {
            for l in self.logits_cpu.iter_mut() {
                *l *= s;
            }
        }
        if let Some(cap) = self.shared.cfg.final_logit_softcap {
            for l in self.logits_cpu.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), EngineError> {
        let cfg = &self.shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        if pos != self.pos {
            return Err(EngineError::Inference(format!(
                "KV cache position mismatch: expected {}, got {pos}",
                self.pos
            )));
        }
        if pos >= self.shared.capacity {
            return Err(EngineError::ContextLengthExceeded {
                needed: pos + 1,
                capacity: self.shared.capacity,
            });
        }
        let state = ForwardState {
            pos: pos as u32,
            token,
            _p0: 0,
            _p1: 0,
        };
        self.shared
            .queue
            .write_buffer(&self.state_buf, 0, bytemuck::bytes_of(&state));
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-forward"),
                });
        Self::encode_step(&mut encoder, &self.shared.pipelines, &self.embed_step);
        for steps in &self.layer_steps {
            for step in steps {
                Self::encode_step(&mut encoder, &self.shared.pipelines, step);
            }
        }
        if need_logits {
            for step in &self.out_steps {
                Self::encode_step(&mut encoder, &self.shared.pipelines, step);
            }
            let bytes = (cfg.n_vocab * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &self.act,
                self.shared.act_layout.logits as u64 * 4,
                &self.staging,
                0,
                bytes,
            );
        }
        self.shared.queue.submit(Some(encoder.finish()));
        self.pos = pos + 1;
        if need_logits {
            self.read_logits()?;
        }
        Ok(())
    }

    /// Run one token at `pos`, returning logits for the next token.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<&[f32], EngineError> {
        self.forward(token, pos, true)?;
        Ok(&self.logits_cpu)
    }

    /// Prefill helper: update KV state without computing/copying logits.
    pub fn forward_token_no_logits(&mut self, token: u32, pos: usize) -> Result<(), EngineError> {
        self.forward(token, pos, false)
    }
}

/// Create one shared GPU context and `slots` independent sequences sharing the weights.
pub(crate) fn create_gpu_runners(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
) -> Result<(Vec<GpuRunner>, String), String> {
    let shared = Arc::new(GpuShared::new(gguf, cfg.clone(), capacity)?);
    let label = shared.adapter_label.clone();
    let count = slots.max(1);
    let mut runners = Vec::with_capacity(count);
    for _ in 0..count {
        runners.push(shared.create_runner()?);
    }
    Ok((runners, label))
}
