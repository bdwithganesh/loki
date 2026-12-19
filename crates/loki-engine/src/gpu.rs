//! Pure-Rust GPU compute backend built on `wgpu` + WGSL shaders.
//!
//! Weights are uploaded once at load time in the configured GPU weight format
//! (packed f16 by default, full f32, or per-row blockwise Q8_0) and kept in
//! storage buffers. Each token performs the whole transformer forward pass on
//! the GPU: embedding lookup -> per-layer RMSNorm/QKV projections/RoPE/KV
//! store/attention/FFN/residuals -> output norm + vocabulary projection. Only
//! the final logits are copied back to the CPU for sampling.
//!
//! The backend supports dense architectures (`llama`, `mistral`, `qwen2`,
//! `qwen3`); MoE models currently stay on the CPU backend.

use std::collections::HashMap;
use std::sync::{mpsc, Arc};

use bytemuck::{Pod, Zeroable};
use loki_gguf::GgufFile;
use wgpu::util::DeviceExt;

use crate::config::{GpuWeightFormat, ModelConfig};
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
struct GateUpParams {
    rows: u32,
    cols: u32,
    in_off: u32,
    out_off: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResNormParams {
    n: u32,
    x_off: u32,
    delta_off: u32,
    norm_off: u32,
    weight_off: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnParams {
    q_off: u32,
    scores_off: u32,
    out_off: u32,
    key_dim: u32,
    value_dim: u32,
    group_size: u32,
    k_base: u32,
    k_dim: u32,
    v_base: u32,
    v_dim: u32,
    score_stride: u32,
    scale: f32,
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
    Attn { gx: u32 },
    GateUp { gx: u32, gy: u32 },
    ResNorm { gx: u32 },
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
    attn: wgpu::ComputePipeline,
    gate_up: wgpu::ComputePipeline,
    residual_rmsnorm: wgpu::ComputePipeline,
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
    weight_format: GpuWeightFormat,
    first_layer: usize,
    num_layers: usize,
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
    embed_step: Option<Step>,
    pre_steps: Vec<Step>,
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
    dummy: &'a wgpu::Buffer,
    params: Vec<wgpu::Buffer>,
}

impl Builder<'_> {
    fn push<T: Pod>(&mut self, kind: StepKind, params: T, weight: &wgpu::Buffer) -> Step {
        self.push2(kind, params, weight, self.dummy)
    }

    fn push2<T: Pod>(
        &mut self,
        kind: StepKind,
        params: T,
        weight: &wgpu::Buffer,
        weight2: &wgpu::Buffer,
    ) -> Step {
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
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: weight2.as_entire_binding(),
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

/// Quantize a row-major f32 matrix into Q8_0 GPU storage.
///
/// Each 32-value block becomes 9 `u32` words (36 bytes = 9 bits/value):
/// words `0..8` hold the 32 signed bytes (`q_i8 = round(x / scale).clamp(-127, 127)`)
/// little-endian, and word 8 holds `bitcast<f32>(scale * 127.0)` where
/// `scale = amax / 127.0`. Decoding is `unpack4x8snorm(word) * stored_scale`.
fn quantize_q8_0(name: &str, values: &[f32], cols: usize) -> Result<Vec<u32>, String> {
    if cols == 0 || cols % 32 != 0 {
        return Err(format!(
            "GPU q8_0 weights require matrix widths divisible by 32, but '{name}' has {cols} columns; use --gpu-weights f16 or f32"
        ));
    }
    if values.is_empty() || values.len() % cols != 0 {
        return Err(format!(
            "GPU q8_0 weights require a non-empty row-major matrix, but '{name}' has {} values for {cols} columns",
            values.len()
        ));
    }
    let blocks = values.len() / 32;
    let mut words: Vec<u32> = Vec::with_capacity(blocks * 9);
    for row in values.chunks_exact(cols) {
        for block in row.chunks_exact(32) {
            let mut amax = 0f32;
            for &v in block {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax == 0.0 || !amax.is_finite() {
                words.extend_from_slice(&[0u32; 9]);
                continue;
            }
            let scale = amax / 127.0;
            let inv_scale = 1.0 / scale;
            let stored_scale = scale * 127.0;
            for w in 0..8 {
                let mut word = 0u32;
                for j in 0..4 {
                    let q = (block[w * 4 + j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    word |= (q as u8 as u32) << (j * 8);
                }
                words.push(word);
            }
            words.push(stored_scale.to_bits());
        }
    }
    Ok(words)
}

impl GpuShared {
    /// Create the shared GPU context, upload all weights once, and compile pipelines.
    fn new(
        gguf: &GgufFile,
        cfg: ModelConfig,
        capacity: usize,
        weight_format: GpuWeightFormat,
        gpu_layers: usize,
    ) -> Result<Self, String> {
        let weight_f16 = weight_format == GpuWeightFormat::F16;
        let weight_q8 = weight_format == GpuWeightFormat::Q8_0;
        let total_layers = cfg.n_layer;
        let num_layers = gpu_layers.max(1).min(total_layers);
        let first_layer = total_layers - num_layers;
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
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
                match weight_format {
                    GpuWeightFormat::F16 => include_str!("shaders/matvec_f16.wgsl"),
                    GpuWeightFormat::Q8_0 => include_str!("shaders/matvec_q8.wgsl"),
                    GpuWeightFormat::F32 => include_str!("shaders/matvec.wgsl"),
                },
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
            attn: make_pipeline(
                &device,
                &layout,
                "loki-attn-fused",
                include_str!("shaders/attn_fused.wgsl"),
            ),
            gate_up: make_pipeline(
                &device,
                &layout,
                "loki-gate-up-silu",
                match weight_format {
                    GpuWeightFormat::F16 => include_str!("shaders/gate_up_silu_f16.wgsl"),
                    GpuWeightFormat::Q8_0 => include_str!("shaders/gate_up_silu_q8.wgsl"),
                    GpuWeightFormat::F32 => include_str!("shaders/gate_up_silu.wgsl"),
                },
            ),
            residual_rmsnorm: make_pipeline(
                &device,
                &layout,
                "loki-residual-rmsnorm",
                include_str!("shaders/residual_rmsnorm.wgsl"),
            ),
            embed: make_pipeline(
                &device,
                &layout,
                "loki-embed",
                match weight_format {
                    GpuWeightFormat::F16 => include_str!("shaders/embed_f16.wgsl"),
                    GpuWeightFormat::Q8_0 => include_str!("shaders/embed_q8.wgsl"),
                    GpuWeightFormat::F32 => include_str!("shaders/embed.wgsl"),
                },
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

        // --- 1-D helper vectors in `aux` (only for layers resident on the GPU) ---
        let mut aux: Vec<f32> = Vec::new();
        let mut layer_aux: Vec<LayerAux> = Vec::with_capacity(num_layers);
        for l in first_layer..n_layer {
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

        // --- Weight matrices: only the GPU-resident layers + output head ---
        let has_output = gguf.tensor("output.weight").is_some();
        let mut weight_names: Vec<String> = Vec::new();
        if first_layer == 0 || !has_output {
            weight_names.push("token_embd.weight".to_string());
        }
        if has_output {
            weight_names.push("output.weight".to_string());
        }
        for l in first_layer..n_layer {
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
            let (buf, bytes) = if weight_f16 {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| format!("tensor '{name}' missing"))?;
                if info.dims[0] % 2 != 0 || values.len() % 2 != 0 {
                    return Err(format!(
                        "GPU f16 weights require even matrix widths, but '{name}' has {} columns; use --gpu-weights f32",
                        info.dims[0]
                    ));
                }
                let mut words: Vec<u32> = Vec::with_capacity(values.len() / 2);
                for pair in values.chunks_exact(2) {
                    let lo = half::f16::from_f32(pair[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(pair[1]).to_bits() as u32;
                    words.push(lo | (hi << 16));
                }
                let bytes = (words.len() as u64) * 4;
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
                    contents: bytemuck::cast_slice(&words),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                (buf, bytes)
            } else if weight_q8 {
                let info = gguf
                    .tensor(name)
                    .ok_or_else(|| format!("tensor '{name}' missing"))?;
                let cols = info.dims[0] as usize;
                let words = quantize_q8_0(name, &values, cols)?;
                let bytes = (words.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
                if bytes > max_buffer || bytes > max_binding {
                    return Err(format!(
                        "GPU q8_0 tensor '{name}' needs {} MiB, above the GPU storage-buffer limit ({} MiB binding / {} MiB buffer)",
                        bytes / (1024 * 1024),
                        max_binding / (1024 * 1024),
                        max_buffer / (1024 * 1024)
                    ));
                }
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(name),
                    contents: bytemuck::cast_slice(&words),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                (buf, bytes)
            } else {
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
                (buf, bytes)
            };
            let _ = bytes;
            weight_index.insert(name.clone(), weight_buffers.len());
            weight_buffers.push(buf);
        }
        let embed_idx = weight_index.get("token_embd.weight").copied().unwrap_or(0);
        let output_idx = if has_output {
            weight_index["output.weight"]
        } else {
            weight_index["token_embd.weight"]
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
        let kv_floats = num_layers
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
            weight_format,
            first_layer,
            num_layers,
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
        let first_layer = self.first_layer;
        let num_layers = self.num_layers;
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
            dummy: dummy_weight,
            params: Vec::new(),
        };
        let embed_step = if first_layer == 0 {
            let embed_gx = match self.weight_format {
                GpuWeightFormat::F16 => div_ceil(e / 2, WG),
                GpuWeightFormat::Q8_0 => div_ceil(e / 4, WG),
                GpuWeightFormat::F32 => div_ceil(e, WG),
            };
            Some(builder.push(
                StepKind::Embed { gx: embed_gx },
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
            ))
        } else {
            None
        };

        let kv_dim_u = kv_dim as u32;
        let v_dim_u = v_dim as u32;
        let scores_stride = capacity as u32;
        let attn_scale = 1.0 / (cfg.key_len as f32).sqrt();

        // Initial attention RMSNorm (layer 0) before entering the layer loop.
        let mut pre_steps = Vec::with_capacity(1);
        pre_steps.push(builder.push(
            StepKind::RmsNorm { gx: 1 },
            NormParams {
                n: e as u32,
                in_off: act_layout.x,
                out_off: act_layout.norm,
                weight_off: layer_aux[0].attn_norm,
                eps: cfg.rms_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            },
            dummy_weight,
        ));

        let mut layer_steps: Vec<Vec<Step>> = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            let l = first_layer + idx;
            let lp = |s: &str| format!("blk.{l}.{s}.weight");
            let la = &layer_aux[idx];
            let mut steps: Vec<Step> = Vec::with_capacity(12);

            macro_rules! matvec {
                ($rows:expr, $cols:expr, $in_off:expr, $out_off:expr, $bias:expr, $name:expr) => {{
                    let rows: usize = $rows;
                    builder.push(
                        StepKind::Matvec {
                            gx: (rows as u32).min(65535),
                            gy: div_ceil(rows, 65535),
                        },
                        MatvecParams {
                            rows: rows as u32,
                            cols: $cols as u32,
                            in_off: $in_off,
                            out_off: $out_off,
                            bias_off: $bias,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        },
                        &weight_buffers[weight_index[&lp($name)]],
                    )
                }};
            }

            // Q, K, V projections from the already-normalized `norm` buffer.
            steps.push(matvec!(
                q_dim,
                e,
                act_layout.norm,
                act_layout.q,
                la.q_bias.unwrap_or(NO_BIAS),
                "attn_q"
            ));
            steps.push(matvec!(
                kv_dim,
                e,
                act_layout.norm,
                act_layout.k,
                la.k_bias.unwrap_or(NO_BIAS),
                "attn_k"
            ));
            steps.push(matvec!(
                v_dim,
                e,
                act_layout.norm,
                act_layout.v,
                la.v_bias.unwrap_or(NO_BIAS),
                "attn_v"
            ));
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
            let k_base = (idx * k_layer / 2) as u32;
            let v_base = ((num_layers * k_layer + idx * v_layer) / 2) as u32;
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
            // Fused attention: scores + softmax + weighted V in one dispatch per head.
            steps.push(builder.push(
                StepKind::Attn { gx: n_head as u32 },
                AttnParams {
                    q_off: act_layout.q,
                    scores_off: act_layout.scores,
                    out_off: act_layout.attn,
                    key_dim: cfg.key_len as u32,
                    value_dim: cfg.value_len as u32,
                    group_size: cfg.gqa_group() as u32,
                    k_base,
                    k_dim: kv_dim_u / 2,
                    v_base,
                    v_dim: v_dim_u / 2,
                    score_stride: scores_stride,
                    scale: attn_scale,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                dummy_weight,
            ));
            // Output projection.
            steps.push(matvec!(
                e,
                o_dim,
                act_layout.attn,
                act_layout.attn_out,
                la.o_bias.unwrap_or(NO_BIAS),
                "attn_output"
            ));
            // Residual add + next RMSNorm (FFN norm) fused.
            steps.push(builder.push(
                StepKind::ResNorm { gx: 1 },
                ResNormParams {
                    n: e as u32,
                    x_off: act_layout.x,
                    delta_off: act_layout.attn_out,
                    norm_off: act_layout.norm,
                    weight_off: la.ffn_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
                dummy_weight,
            ));
            // Fused gate + up projections and SwiGLU activation.
            steps.push(builder.push2(
                StepKind::GateUp {
                    gx: (ff as u32).min(65535),
                    gy: div_ceil(ff, 65535),
                },
                GateUpParams {
                    rows: ff as u32,
                    cols: e as u32,
                    in_off: act_layout.norm,
                    out_off: act_layout.ffn_act,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
                &weight_buffers[weight_index[&lp("ffn_gate")]],
                &weight_buffers[weight_index[&lp("ffn_up")]],
            ));
            steps.push(matvec!(
                e,
                ff,
                act_layout.ffn_act,
                act_layout.ffn_out,
                NO_BIAS,
                "ffn_down"
            ));
            let next_norm = if idx + 1 < num_layers {
                layer_aux[idx + 1].attn_norm
            } else {
                output_norm
            };
            // Residual add + next layer attention norm (or final output norm).
            steps.push(builder.push(
                StepKind::ResNorm { gx: 1 },
                ResNormParams {
                    n: e as u32,
                    x_off: act_layout.x,
                    delta_off: act_layout.ffn_out,
                    norm_off: act_layout.norm,
                    weight_off: next_norm,
                    eps: cfg.rms_eps,
                    _p0: 0,
                    _p1: 0,
                },
                dummy_weight,
            ));
            layer_steps.push(steps);
        }

        // Vocabulary projection from the final `norm` produced by the last layer.
        let mut out_steps = Vec::with_capacity(1);
        out_steps.push(builder.push(
            StepKind::Matvec {
                gx: (vocab as u32).min(65535),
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
            pre_steps,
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

    /// Index of the first transformer layer resident on the GPU. Layers
    /// `0..first_layer()` run on the CPU in hybrid mode; in full-GPU mode this
    /// is `0`.
    pub fn first_layer(&self) -> usize {
        self.shared.first_layer
    }

    /// Number of transformer layers resident on the GPU.
    pub fn num_layers(&self) -> usize {
        self.shared.num_layers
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
            StepKind::Attn { gx } => (&pipelines.attn, gx, 1),
            StepKind::GateUp { gx, gy } => (&pipelines.gate_up, gx, gy),
            StepKind::ResNorm { gx } => (&pipelines.residual_rmsnorm, gx, 1),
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

    fn validate_pos(&self, pos: usize) -> Result<(), EngineError> {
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
        Ok(())
    }

    fn encode_layers(&self, encoder: &mut wgpu::CommandEncoder, need_logits: bool) {
        for step in &self.pre_steps {
            Self::encode_step(encoder, &self.shared.pipelines, step);
        }
        for steps in &self.layer_steps {
            for step in steps {
                Self::encode_step(encoder, &self.shared.pipelines, step);
            }
        }
        if need_logits {
            for step in &self.out_steps {
                Self::encode_step(encoder, &self.shared.pipelines, step);
            }
            let bytes = (self.shared.cfg.n_vocab * 4) as u64;
            encoder.copy_buffer_to_buffer(
                &self.act,
                self.shared.act_layout.logits as u64 * 4,
                &self.staging,
                0,
                bytes,
            );
        }
    }

    fn write_state(&self, pos: usize, token: u32) {
        let state = ForwardState {
            pos: pos as u32,
            token,
            _p0: 0,
            _p1: 0,
        };
        self.shared
            .queue
            .write_buffer(&self.state_buf, 0, bytemuck::bytes_of(&state));
    }

    fn forward(&mut self, token: u32, pos: usize, need_logits: bool) -> Result<(), EngineError> {
        let cfg = &self.shared.cfg;
        if token as usize >= cfg.n_vocab {
            return Err(EngineError::InvalidToken(token));
        }
        self.validate_pos(pos)?;
        if self.embed_step.is_none() {
            return Err(EngineError::Inference(
                "GPU runner has no embedding step; use forward_from_hidden".to_string(),
            ));
        }
        self.write_state(pos, token);
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-forward"),
                });
        if let Some(embed) = &self.embed_step {
            Self::encode_step(&mut encoder, &self.shared.pipelines, embed);
        }
        self.encode_layers(&mut encoder, need_logits);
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

    /// Run GPU-resident layers from an externally computed hidden state (hybrid offload).
    pub fn forward_from_hidden(
        &mut self,
        hidden: &[f32],
        pos: usize,
        need_logits: bool,
    ) -> Result<Option<&[f32]>, EngineError> {
        let cfg = &self.shared.cfg;
        if hidden.len() != cfg.n_embd {
            return Err(EngineError::Inference(format!(
                "hidden state length {} does not match embedding width {}",
                hidden.len(),
                cfg.n_embd
            )));
        }
        self.validate_pos(pos)?;
        self.write_state(pos, 0);
        self.shared.queue.write_buffer(
            &self.act,
            self.shared.act_layout.x as u64 * 4,
            bytemuck::cast_slice(hidden),
        );
        let mut encoder =
            self.shared
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-forward-hybrid"),
                });
        self.encode_layers(&mut encoder, need_logits);
        self.shared.queue.submit(Some(encoder.finish()));
        self.pos = pos + 1;
        if need_logits {
            self.read_logits()?;
            Ok(Some(&self.logits_cpu))
        } else {
            Ok(None)
        }
    }
}

/// Create one shared GPU context and `slots` independent sequences sharing the weights.
pub(crate) fn create_gpu_runners(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
) -> Result<(Vec<GpuRunner>, String), String> {
    create_gpu_runners_partial(gguf, cfg, capacity, slots, weight_format, cfg.n_layer)
}

/// Create shared partial GPU context: the last `gpu_layers` layers plus the output head.
pub(crate) fn create_gpu_runners_partial(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    capacity: usize,
    slots: usize,
    weight_format: GpuWeightFormat,
    gpu_layers: usize,
) -> Result<(Vec<GpuRunner>, String), String> {
    if gpu_layers == 0 || gpu_layers > cfg.n_layer {
        return Err(format!(
            "invalid partial GPU layer count {gpu_layers}: model has {} layers",
            cfg.n_layer
        ));
    }
    let shared = Arc::new(GpuShared::new(
        gguf,
        cfg.clone(),
        capacity,
        weight_format,
        gpu_layers,
    )?);
    let label = shared.adapter_label.clone();
    let count = slots.max(1);
    let mut runners = Vec::with_capacity(count);
    for _ in 0..count {
        runners.push(shared.create_runner()?);
    }
    Ok((runners, label))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_q8_block(words: &[u32]) -> Vec<f32> {
        let scale = f32::from_bits(words[8]);
        let mut out = Vec::with_capacity(32);
        for w in 0..8 {
            for j in 0..4 {
                let b = ((words[w] >> (j * 8)) & 0xff) as u8 as i8;
                out.push((b as f32 / 127.0) * scale);
            }
        }
        out
    }

    #[test]
    fn q8_0_quantize_layout_and_roundtrip() {
        let mut values = Vec::new();
        for i in 0..64 {
            values.push((i as f32 - 32.0) * 0.125 + 0.01);
        }
        values.extend_from_slice(&[0.0f32; 32]);
        let words = quantize_q8_0("test", &values, 32).unwrap();
        assert_eq!(words.len(), 3 * 9);
        assert!(words[18..27].iter().all(|&w| w == 0));
        assert!(decode_q8_block(&words[18..27]).iter().all(|&v| v == 0.0));
        for b in 0..2 {
            let src = &values[b * 32..(b + 1) * 32];
            let decoded = decode_q8_block(&words[b * 9..(b + 1) * 9]);
            let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let step = amax / 127.0;
            for (&x, &y) in src.iter().zip(decoded.iter()) {
                assert!((x - y).abs() <= step + 1e-5, "x={x} y={y} step={step}");
            }
        }
    }

    #[test]
    fn q8_0_rejects_width_not_multiple_of_32() {
        let err = quantize_q8_0("bad", &[1.0; 48], 48).unwrap_err();
        assert!(err.contains("divisible by 32"));
        assert!(err.contains("--gpu-weights f16 or f32"));
    }

    #[test]
    fn q8_0_layout_matches_shader_indexing() {
        let mut values = vec![0.0f32; 128];
        for (i, v) in values.iter_mut().enumerate() {
            *v = (i as f32 * 0.37).sin();
        }
        let words = quantize_q8_0("m", &values, 64).unwrap();
        assert_eq!(words.len(), 2 * 2 * 9);
        let cols = 64usize;
        for row in 0..2 {
            for block in 0..2 {
                let base = row * (cols / 32) * 9 + block * 9;
                let scale = f32::from_bits(words[base + 8]);
                let src = &values[row * cols + block * 32..row * cols + (block + 1) * 32];
                let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
                assert!((scale - amax).abs() <= f32::EPSILON * amax.max(1.0));
            }
        }
    }
}
