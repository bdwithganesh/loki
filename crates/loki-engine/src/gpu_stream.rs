//! Experts of long prompts, shared between the CPU and the GPU.
//!
//! While a token is generated, an expert outside video memory is best evaluated
//! where it is: sending 10 MB over the bus for one product takes longer than the
//! product. A chunk of a prompt sends dozens or hundreds of tokens to the same
//! expert, and then the bus is the cheap part and the arithmetic is not. So the
//! experts with the most tokens are sent to the GPU, one after the other, while
//! the CPU works on the others.
//!
//! The split follows from the measured speed of both sides, so a slow bus, an
//! integrated GPU or a small CPU move it by themselves. Without a suitable GPU or
//! with weight types that have no kernel here, the CPU does everything.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use wgpu::util::DeviceExt;

use crate::gpu_context::{Placement, Resize};
use crate::gpu_gemm::{self, Groups, GROUP_TOKENS, UNIT_BYTES};
use crate::gpu_mapped::MappedBuffer;
use crate::host_experts::{EvalScratch, ExpertActivation, ExpertShape, HostExperts, RoutedExpert};
use crate::EngineError;

/// Experts that the GPU works on at the same time. One alone, with few tokens,
/// does not fill a large GPU.
const TOGETHER: usize = 4;
/// Groups of [`TOGETHER`] experts in memory: one arrives, one waits, one is in
/// work.
const GROUPS: usize = 3;
const STAGES: usize = GROUPS * TOGETHER;
/// Threads that copy experts into the memory the GPU reads from.
const COPIERS: usize = 3;
const PARAM_WORDS: usize = 12;
/// Where the weights start in a stage, after the parameters. No GPU wants a
/// larger alignment.
const WEIGHTS_AT: usize = 256;
fn stream_err(msg: impl std::fmt::Display) -> EngineError {
    EngineError::Inference(format!("expert stream: {msg}"))
}

/// An expert and the tokens it serves, with their weights.
struct Work {
    expert: u32,
    tokens: Vec<(u32, f32)>,
}

/// What an expert of a layer costs.
#[derive(Debug, Clone, Copy)]
struct Cost {
    /// Products per token.
    products: f64,
    /// Size of the weights.
    bytes: f64,
}

/// Seconds that the two sides need, corrected after every layer.
#[derive(Debug, Clone, Copy)]
struct Rates {
    /// Per product on the CPU.
    cpu: f64,
    /// Per byte sent to the GPU.
    bus: f64,
    /// Per product on the GPU.
    gpu: f64,
    /// The GPU computes while weights arrive.
    overlap: bool,
}

/// Decoding the weights costs as much as this many tokens, on the CPU and on the
/// GPU.
const CPU_DECODE_TOKENS: f64 = 5.5;
const GPU_DECODE_TOKENS: f64 = 24.0;

impl Rates {
    fn cpu_seconds(&self, tokens: usize, cost: Cost) -> f64 {
        (tokens as f64 + CPU_DECODE_TOKENS) * cost.products * self.cpu
    }

    /// Bus and arithmetic for one expert.
    fn gpu_seconds(&self, tokens: usize, cost: Cost) -> [f64; 2] {
        let tokens = tokens.next_multiple_of(GROUP_TOKENS) as f64 + GPU_DECODE_TOKENS;
        [cost.bytes * self.bus, tokens * cost.products * self.gpu]
    }

    /// Time of the GPU for experts that need `[bus, arithmetic]` together.
    fn gpu_total(&self, [bus, gpu]: [f64; 2]) -> f64 {
        if self.overlap {
            bus.max(gpu)
        } else {
            bus + gpu
        }
    }

    /// How many of the experts, which come with the most tokens first, the GPU
    /// should take so that both sides are done as early as possible. Also the
    /// seconds that the CPU and the GPU will need.
    fn split(&self, tokens: &[usize], cost: Cost) -> (usize, f64, [f64; 2]) {
        let mut cpu: f64 = tokens.iter().map(|&t| self.cpu_seconds(t, cost)).sum();
        let mut gpu = [0.0; 2];
        let mut best = (0, cpu, gpu);
        for (index, &tokens) in tokens.iter().enumerate() {
            cpu -= self.cpu_seconds(tokens, cost);
            let [bus, work] = self.gpu_seconds(tokens, cost);
            gpu = [gpu[0] + bus, gpu[1] + work];
            if cpu.max(self.gpu_total(gpu)) < best.1.max(self.gpu_total(best.2)) {
                best = (index + 1, cpu, gpu);
            }
        }
        best
    }

    /// Correct the rates by half of what they were wrong, so that a single
    /// outlier does little harm.
    fn learn(&mut self, cpu: (f64, f64), gpu: (f64, [f64; 2])) {
        let factor = |time: f64, expected: f64| {
            if expected > 0.0 {
                (1.0 + (time / expected).clamp(0.2, 5.0)) / 2.0
            } else {
                1.0
            }
        };
        self.cpu *= factor(cpu.0, cpu.1);
        let (time, expected) = gpu;
        let factor = factor(time, self.gpu_total(expected));
        // Of two things that happen at once, only the longer one is known.
        if !self.overlap || expected[0] >= expected[1] {
            self.bus *= factor;
        }
        if !self.overlap || expected[1] >= expected[0] {
            self.gpu *= factor;
        }
    }
}

/// Memory for one expert: parameters, weights and routes.
enum Memory {
    /// Written by the CPU where the kernels read it.
    Direct(MappedBuffer),
    /// Written to main memory and copied by the GPU.
    Copied {
        staging: wgpu::Buffer,
        target: wgpu::Buffer,
        mapped: Arc<AtomicBool>,
    },
}

struct Stage {
    memory: Memory,
    /// Of `gate_up` and `down`.
    bindings: [wgpu::BindGroup; 2],
}

/// Kernels for both sizes of [`Groups`].
struct Pipelines {
    gate_up: [wgpu::ComputePipeline; 2],
    down: [wgpu::ComputePipeline; 2],
}

struct Gpu {
    layout: wgpu::PipelineLayout,
    pipelines: HashMap<[&'static str; 3], Pipelines>,
    stages: Vec<Stage>,
    /// The experts of a group add to different sums: the first to the ones of the
    /// stream, the others to these, which have to be added to the former.
    more_sums: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    rates: Option<Rates>,
}

/// Buffers that only long prompts need, made for the first one.
#[derive(Default)]
pub(crate) enum OnDemand<T> {
    #[default]
    Unused,
    Ready(Box<T>),
    /// There is no memory for them.
    Failed,
}

impl<T> OnDemand<T> {
    /// The buffers: for `most` tokens or, if they do not fit into the memory, for
    /// fewer, but for no fewer than `fewest`.
    pub(crate) fn get(
        &mut self,
        fewest: usize,
        most: usize,
        new: impl Fn(usize) -> Result<T, EngineError>,
    ) -> Option<&mut T> {
        if matches!(self, Self::Unused) {
            let sizes = std::iter::successors(Some(most), |tokens| Some(tokens / 4));
            let made = sizes
                .take_while(|&tokens| tokens >= fewest.max(1))
                .find_map(|tokens| new(tokens).ok());
            *self = made.map_or(Self::Failed, |made| Self::Ready(Box::new(made)));
        }
        match self {
            Self::Ready(made) => Some(made),
            _ => None,
        }
    }
}

/// Evaluates the experts of a layer for all tokens of a prompt chunk.
pub(crate) struct ExpertStream {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    inputs: wgpu::Buffer,
    sums: wgpu::Buffer,
    /// Sums of the experts on the CPU, and their addition to `sums`.
    cpu_sums: wgpu::Buffer,
    add_cpu: wgpu::BindGroup,
    add: wgpu::ComputePipeline,
    gpu: Option<Gpu>,
    out: Vec<f32>,
    scratch: EvalScratch,
}

const ADD: &str = "
@group(0) @binding(0) var<storage, read> summand: array<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let i = id.x + id.y * n.x * 256u;
    if (i < arrayLength(&sums)) {
        sums[i] += summand[i];
    }
}";

impl ExpertStream {
    /// For chunks of up to `tokens` tokens.
    pub(crate) fn new(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        host: &HostExperts,
        tokens: usize,
    ) -> Result<Self, EngineError> {
        let shapes: Vec<[ExpertShape; 3]> = host.shapes().map(|(shapes, _)| shapes).collect();
        let [gate, ..] = shapes
            .first()
            .ok_or_else(|| stream_err("the model has no experts"))?;
        let bytes = (tokens * gate.cols * 4) as u64;
        let (inputs, sums, cpu_sums) = {
            let resize = Resize::begin(device, queue);
            let near = |label: &str| resize.allocate(label, bytes, Placement::Vram);
            (
                near("loki-expert-inputs")?,
                near("loki-expert-sums")?,
                near("loki-expert-cpu-sums")?,
            )
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-expert-add"),
            source: wgpu::ShaderSource::Wgsl(ADD.into()),
        });
        let add = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("loki-expert-add"),
            layout: None,
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        let add_cpu = bind_sums(device, &add, &cpu_sums, &sums);
        let mut stream = Self {
            device: Arc::clone(device),
            queue: Arc::clone(queue),
            inputs,
            sums,
            cpu_sums,
            add_cpu,
            add,
            gpu: None,
            out: Vec::new(),
            scratch: EvalScratch::default(),
        };
        let supported = shapes
            .iter()
            .flatten()
            .all(|shape| gpu_gemm::fits(shape.ty, shape.rows, shape.cols, shape.row_bytes));
        let limits = device.limits();
        if supported && limits.max_compute_workgroup_storage_size >= gpu_gemm::WORKGROUP_BYTES {
            // Without memory for it, the CPU does the work.
            stream.gpu = Gpu::new(&stream, &shapes, tokens).ok();
        }
        Ok(stream)
    }

    /// Video memory of a stream for chunks of `tokens` tokens and experts of
    /// `expert_bytes`.
    pub(crate) fn vram_bytes(n_embd: usize, n_ff: usize, expert_bytes: u64, tokens: usize) -> u64 {
        let row = |values: usize| (tokens * values * 4) as u64;
        // Rounding up the sizes of the matrices adds next to nothing.
        let stage = WEIGHTS_AT as u64 + expert_bytes + tokens as u64 * 8;
        // Inputs, the sums of the CPU and one per expert of a group.
        (2 + TOGETHER as u64) * row(n_embd) + TOGETHER as u64 * row(n_ff) + STAGES as u64 * stage
    }

    /// Where the caller puts the inputs of the experts, `[tokens, n_embd]`.
    pub(crate) fn inputs(&self) -> &wgpu::Buffer {
        &self.inputs
    }

    /// Where [`Self::evaluate`] leaves the sums, `[tokens, n_embd]`.
    pub(crate) fn sums(&self) -> &wgpu::Buffer {
        &self.sums
    }

    /// Return the memory that only long prompts need.
    pub(crate) fn shrink(&mut self) {
        self.scratch.shrink();
        self.out = Vec::new();
    }

    /// `sums[t] = sum over routes of t: weight * expert(x[t])`, with `x` also in
    /// [`Self::inputs`]. Returns how many different experts there were.
    pub(crate) fn evaluate(
        &mut self,
        host: &HostExperts,
        layer: usize,
        x: &[f32],
        routes: &[RoutedExpert],
    ) -> Result<usize, EngineError> {
        let ids: Vec<u32> = routes.iter().map(|route| route.expert).collect();
        host.touch(layer, &ids);
        self.out.resize(x.len(), 0.0);
        let works = group_by_expert(routes);
        let Some(gpu) = &mut self.gpu else {
            host.evaluate(layer, x, routes, &mut self.out, &mut self.scratch)?;
            let bytes = bytemuck::cast_slice(&self.out);
            self.queue.write_buffer(&self.sums, 0, bytes);
            return Ok(works.len());
        };
        let (shapes, activation) = host.shape(layer)?;
        let job = Job {
            device: &self.device,
            queue: &self.queue,
            host,
            layer,
            shapes,
            activation,
        };
        gpu.prepare(&job)?;
        let mut rates = match gpu.rates {
            Some(rates) => rates,
            None => gpu.measure(&job)?,
        };
        let tokens: Vec<usize> = works.iter().map(|work| work.tokens.len()).collect();
        let (taken, cpu_expected, gpu_expected) = rates.split(&tokens, job.cost());
        let mut on_gpu = vec![false; ids.iter().max().map_or(0, |&id| id as usize + 1)];
        for work in &works[..taken] {
            on_gpu[work.expert as usize] = true;
        }
        let rest: Vec<RoutedExpert> = routes
            .iter()
            .filter(|route| !on_gpu[route.expert as usize])
            .copied()
            .collect();
        let bytes = std::mem::size_of_val(x) as u64;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.sums, 0, Some(bytes));
        for (sums, _) in gpu.more_sums.iter().take(taken) {
            encoder.clear_buffer(sums, 0, Some(bytes));
        }
        self.queue.submit(Some(encoder.finish()));
        let (out, scratch) = (&mut self.out, &mut self.scratch);
        let (cpu_time, gpu_time) = std::thread::scope(|scope| {
            let sender = (taken > 0).then(|| {
                let (gpu, job, works) = (&*gpu, &job, &works[..taken]);
                scope.spawn(move || {
                    let start = Instant::now();
                    gpu.run(job, works).map(|()| start.elapsed().as_secs_f64())
                })
            });
            let start = Instant::now();
            let cpu = host.evaluate(layer, x, &rest, out, scratch);
            let cpu_time = start.elapsed().as_secs_f64();
            let gpu_time = sender.map_or(Ok(0.0), |sender| {
                sender
                    .join()
                    .unwrap_or_else(|_| Err(stream_err("a thread panicked")))
            })?;
            cpu.map(|()| (cpu_time, gpu_time))
        })?;
        self.queue
            .write_buffer(&self.cpu_sums, 0, bytemuck::cast_slice(&self.out));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.add);
            let groups = (x.len() as u32).div_ceil(256);
            let more = gpu.more_sums.iter().take(taken).map(|(_, add)| add);
            for bindings in more.chain([&self.add_cpu]) {
                pass.set_bind_group(0, bindings, &[]);
                let rows = groups.div_ceil(65_535);
                pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        rates.learn((cpu_time, cpu_expected), (gpu_time, gpu_expected));
        gpu.rates = Some(rates);
        Ok(works.len())
    }
}

/// The experts with their tokens, those with the most tokens first.
fn group_by_expert(routes: &[RoutedExpert]) -> Vec<Work> {
    let mut works: Vec<Work> = Vec::new();
    let mut place: HashMap<u32, usize> = HashMap::new();
    for route in routes {
        let at = *place.entry(route.expert).or_insert_with(|| {
            works.push(Work {
                expert: route.expert,
                tokens: Vec::new(),
            });
            works.len() - 1
        });
        works[at].tokens.push((route.token, route.weight));
    }
    works.sort_by_key(|work| (std::cmp::Reverse(work.tokens.len()), work.expert));
    works
}

/// The layer in work.
struct Job<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    host: &'a HostExperts,
    layer: usize,
    shapes: [ExpertShape; 3],
    activation: ExpertActivation,
}

impl Job<'_> {
    fn kinds(&self) -> Result<[&'static str; 3], EngineError> {
        let [gate, up, down] = self.shapes.map(|shape| gpu_gemm::kind(shape.ty));
        match (gate, up, down) {
            (Some(gate), Some(up), Some(down)) => Ok([gate, up, down]),
            _ => Err(stream_err("a weight type has no kernel")),
        }
    }

    fn cost(&self) -> Cost {
        let products = self.shapes.map(|shape| shape.rows * shape.cols);
        Cost {
            products: products.iter().sum::<usize>() as f64,
            bytes: weight_bytes(&self.shapes) as f64,
        }
    }

    /// Offsets in bytes of the matrices from the start of the weights, and of the
    /// routes after them.
    fn offsets(&self) -> [usize; 4] {
        let [gate, up, down] = self.shapes.map(matrix_bytes);
        [0, gate, gate + up, gate + up + down]
    }

    fn params(&self, tokens: usize) -> [u32; PARAM_WORDS] {
        let [gate, up, down, routes] = self.offsets();
        let (activation, limit) = match self.activation {
            ExpertActivation::Silu => (0, 0.0),
            ExpertActivation::SiluClamped(limit) => (1, limit),
            ExpertActivation::OaiClamped => (2, crate::minimaxm3::ops::SWIGLU_LIMIT),
        };
        let [first, ..] = self.shapes;
        [
            tokens as u32,
            (routes / UNIT_BYTES) as u32,
            first.cols as u32,
            first.rows as u32,
            (gate / 4) as u32,
            (up / 4) as u32,
            (down / 4) as u32,
            activation,
            f32::to_bits(limit),
            0,
            0,
            0,
        ]
    }

    /// Bytes of a stage with an expert and `tokens` routes.
    fn stage_bytes(&self, tokens: usize) -> usize {
        WEIGHTS_AT + weight_bytes(&self.shapes) + (tokens * 8).next_multiple_of(UNIT_BYTES)
    }

    /// Write an expert with its parameters and routes to a stage.
    fn write(&self, work: &Work, stage: &mut [u8]) -> Result<(), EngineError> {
        let params = self.params(work.tokens.len());
        stage[..PARAM_WORDS * 4].copy_from_slice(bytemuck::cast_slice(&params));
        let weights = &mut stage[WEIGHTS_AT..];
        let [gate, up, down, routes] = self.offsets();
        self.host
            .for_each_ready(self.layer, &[work.expert], |ready| {
                for (_, view) in ready {
                    for (at, bytes) in [(gate, view.gate), (up, view.up), (down, view.down)] {
                        weights[at..at + bytes.len()].copy_from_slice(bytes);
                    }
                }
                Ok(())
            })?;
        let list: Vec<u32> = work
            .tokens
            .iter()
            .flat_map(|&(token, weight)| [token, weight.to_bits()])
            .collect();
        let list = bytemuck::cast_slice(&list);
        weights[routes..routes + list.len()].copy_from_slice(list);
        Ok(())
    }
}

fn matrix_bytes(shape: ExpertShape) -> usize {
    (shape.rows * shape.row_bytes).next_multiple_of(UNIT_BYTES)
}

fn weight_bytes(shapes: &[ExpertShape; 3]) -> usize {
    shapes.iter().copied().map(matrix_bytes).sum()
}

fn bind_sums(
    device: &wgpu::Device,
    add: &wgpu::ComputePipeline,
    from: &wgpu::Buffer,
    to: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loki-expert-add"),
        layout: &add.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: from.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: to.as_entire_binding(),
            },
        ],
    })
}

/// Memory of a stage that a copier writes.
#[derive(Clone, Copy)]
struct Target {
    at: *mut u8,
    len: usize,
}

// SAFETY: a stage is written by one copier at a time, see `Gpu::feed`.
unsafe impl Send for Target {}

impl Memory {
    fn new(
        device: &Arc<wgpu::Device>,
        resize: &Resize<'_>,
        bytes: usize,
        direct: bool,
    ) -> Result<Self, EngineError> {
        const LABEL: &str = "loki-expert-stage";
        if direct {
            return MappedBuffer::new(device, LABEL, bytes)
                .map(Memory::Direct)
                .ok_or_else(|| stream_err("no memory that both sides can use"));
        }
        let target = resize.allocate_for(LABEL, bytes as u64, wgpu::BufferUsages::UNIFORM)?;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(LABEL),
            size: target.size(),
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        Ok(Memory::Copied {
            staging,
            target,
            mapped: Arc::new(AtomicBool::new(true)),
        })
    }

    /// What the kernels read.
    fn buffer(&self) -> &wgpu::Buffer {
        match self {
            Memory::Direct(memory) => memory.buffer(),
            Memory::Copied { target, .. } => target,
        }
    }

    /// Where the CPU writes `len` bytes. The GPU must be done with the stage.
    fn target(&self, device: &wgpu::Device, len: usize) -> Result<Target, EngineError> {
        match self {
            Memory::Direct(memory) => {
                // SAFETY: the stage is free and gets one copier.
                let bytes = unsafe { memory.slice(0..len) };
                Ok(Target {
                    at: bytes.as_mut_ptr(),
                    len,
                })
            }
            Memory::Copied {
                staging, mapped, ..
            } => {
                if !mapped.load(Ordering::Acquire) {
                    device.poll(wgpu::Maintain::Wait);
                }
                if !mapped.load(Ordering::Acquire) {
                    return Err(stream_err("the GPU driver refused to map a buffer"));
                }
                let mut view = staging.slice(..).get_mapped_range_mut();
                assert!(len <= view.len());
                Ok(Target {
                    at: view.as_mut_ptr(),
                    len,
                })
            }
        }
    }

    /// Before the submission: bring `len` written bytes to where the kernels read.
    fn send(&self, encoder: &mut wgpu::CommandEncoder, len: usize) {
        if let Memory::Copied {
            staging,
            target,
            mapped,
        } = self
        {
            mapped.store(false, Ordering::Release);
            staging.unmap();
            encoder.copy_buffer_to_buffer(staging, 0, target, 0, len as u64);
        }
    }

    /// After the submission: get the memory back once the GPU is done.
    fn reclaim(&self) {
        if let Memory::Copied {
            staging, mapped, ..
        } = self
        {
            let mapped = Arc::clone(mapped);
            let slice = staging.slice(..);
            slice.map_async(wgpu::MapMode::Write, move |result| {
                mapped.store(result.is_ok(), Ordering::Release);
            });
        }
    }
}

impl Gpu {
    fn new(
        stream: &ExpertStream,
        shapes: &[[ExpertShape; 3]],
        tokens: usize,
    ) -> Result<Self, EngineError> {
        use wgpu::BufferBindingType as Type;
        let (device, queue) = (&stream.device, &stream.queue);
        let storage = |read_only| Type::Storage { read_only };
        let entries: Vec<wgpu::BindGroupLayoutEntry> = [
            Type::Uniform,
            storage(true),
            storage(true),
            storage(false),
            storage(true),
        ]
        .into_iter()
        .enumerate()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-expert-stream"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-expert-stream"),
            bind_group_layouts: &[&group],
            push_constant_ranges: &[],
        });
        let tables = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-expert-tables"),
            contents: bytemuck::cast_slice(&gpu_gemm::table_words()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let resize = Resize::begin(device, queue);
        let hidden = shapes.iter().map(|[gate, ..]| gate.rows).max().unwrap_or(0);
        let hidden = (0..TOGETHER)
            .map(|_| {
                let bytes = (tokens * hidden * 4) as u64;
                resize.allocate("loki-expert-hidden", bytes, Placement::Vram)
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let more_sums = (1..TOGETHER)
            .map(|_| {
                let bytes = stream.sums.size();
                let sums = resize.allocate("loki-expert-sums", bytes, Placement::Vram)?;
                let add = bind_sums(device, &stream.add, &sums, &stream.sums);
                Ok((sums, add))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let bytes = shapes.iter().map(weight_bytes).max().unwrap_or(0)
            + WEIGHTS_AT
            + (tokens * 8).next_multiple_of(UNIT_BYTES);
        let memories = |direct: bool| {
            (0..STAGES)
                .map(|_| Memory::new(device, &resize, bytes, direct))
                .collect::<Result<Vec<_>, EngineError>>()
        };
        let memories = memories(true).or_else(|_| memories(false))?;
        let stages = memories
            .into_iter()
            .enumerate()
            .map(|(index, memory)| {
                let slot = index % TOGETHER;
                let sums = match slot {
                    0 => &stream.sums,
                    _ => &more_sums[slot - 1].0,
                };
                let bindings =
                    [(&stream.inputs, &hidden[slot]), (&hidden[slot], sums)].map(|(from, to)| {
                        let part = |offset: usize, size: usize| {
                            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: memory.buffer(),
                                offset: offset as u64,
                                size: std::num::NonZeroU64::new(size as u64),
                            })
                        };
                        let resources = [
                            part(0, PARAM_WORDS * 4),
                            part(WEIGHTS_AT, bytes - WEIGHTS_AT),
                            from.as_entire_binding(),
                            to.as_entire_binding(),
                            tables.as_entire_binding(),
                        ];
                        let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
                            .into_iter()
                            .enumerate()
                            .map(|(binding, resource)| wgpu::BindGroupEntry {
                                binding: binding as u32,
                                resource,
                            })
                            .collect();
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("loki-expert-stream"),
                            layout: &group,
                            entries: &entries,
                        })
                    });
                Stage { memory, bindings }
            })
            .collect();
        Ok(Self {
            layout,
            pipelines: HashMap::new(),
            stages,
            more_sums,
            rates: None,
        })
    }

    /// Compile the kernels of the layer.
    fn prepare(&mut self, job: &Job<'_>) -> Result<(), EngineError> {
        let kinds = job.kinds()?;
        if self.pipelines.contains_key(&kinds) {
            return Ok(());
        }
        let modules = Groups::ALL.map(|groups| {
            let source = gpu_gemm::experts(kinds, groups);
            job.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("loki-expert-stream"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
        });
        let pipeline = |module: &wgpu::ShaderModule, entry: &str| {
            job.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.layout),
                    module,
                    entry_point: entry,
                    compilation_options: Default::default(),
                })
        };
        let pipelines = Pipelines {
            gate_up: modules.each_ref().map(|module| pipeline(module, "gate_up")),
            down: modules.each_ref().map(|module| pipeline(module, "down")),
        };
        self.pipelines.insert(kinds, pipelines);
        Ok(())
    }

    fn is_direct(&self) -> bool {
        matches!(self.stages[0].memory, Memory::Direct(_))
    }

    /// First idea of the speeds, from a group of experts that are zero, and a
    /// guess for the CPU.
    fn measure(&self, job: &Job<'_>) -> Result<Rates, EngineError> {
        const TOKENS: usize = 64;
        let [gate, ..] = &job.shapes;
        let bytes = job.stage_bytes(TOKENS);
        let zero = vec![0u8; bytes - WEIGHTS_AT];
        let params = job.params(TOKENS);
        let mut seconds = [0.0; 2];
        // The first round only warms up.
        for _ in 0..2 {
            let mut encoder = job.device.create_command_encoder(&Default::default());
            let start = Instant::now();
            for stage in &self.stages[..TOGETHER] {
                let target = stage.memory.target(job.device, bytes)?;
                // SAFETY: nothing uses the stage, `run` waits for its submissions.
                let target = unsafe { std::slice::from_raw_parts_mut(target.at, target.len) };
                target[..PARAM_WORDS * 4].copy_from_slice(bytemuck::cast_slice(&params));
                target[WEIGHTS_AT..].copy_from_slice(&zero);
            }
            let copied = start.elapsed().as_secs_f64();
            for stage in &self.stages[..TOGETHER] {
                stage.memory.send(&mut encoder, bytes);
            }
            let start = Instant::now();
            job.queue.submit(Some(encoder.finish()));
            job.device.poll(wgpu::Maintain::Wait);
            let sent = start.elapsed().as_secs_f64();
            let mut encoder = job.device.create_command_encoder(&Default::default());
            self.dispatch(job, &mut encoder, 0, &[TOKENS; TOGETHER])?;
            let start = Instant::now();
            job.queue.submit(Some(encoder.finish()));
            for stage in &self.stages[..TOGETHER] {
                stage.memory.reclaim();
            }
            job.device.poll(wgpu::Maintain::Wait);
            let bus = if self.is_direct() { copied } else { sent };
            seconds = [bus, start.elapsed().as_secs_f64()];
        }
        debug_assert!(gate.rows > 0);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let unit = Rates {
            cpu: 1.0 / (threads as f64 * 25e9),
            bus: 1.0,
            gpu: 1.0,
            overlap: self.is_direct(),
        };
        let [bus, gpu] = unit.gpu_seconds(TOKENS, job.cost());
        Ok(Rates {
            bus: seconds[0] / (TOGETHER as f64 * bus),
            gpu: seconds[1] / (TOGETHER as f64 * gpu),
            ..unit
        })
    }

    /// Evaluate the experts of the stages from `first` on, which serve so many
    /// `tokens`.
    fn dispatch(
        &self,
        job: &Job<'_>,
        encoder: &mut wgpu::CommandEncoder,
        first: usize,
        tokens: &[usize],
    ) -> Result<(), EngineError> {
        let pipelines = self
            .pipelines
            .get(&job.kinds()?)
            .ok_or_else(|| stream_err("missing kernels"))?;
        let [gate, _, down] = &job.shapes;
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for (part, pipelines, rows) in [
            (0, &pipelines.gate_up, gate.rows),
            (1, &pipelines.down, down.rows),
        ] {
            let mut set = None;
            for (stage, tokens) in self.stages[first..].iter().zip(tokens) {
                let groups = Groups::of(rows * TOGETHER, *tokens);
                if set.replace(groups) != Some(groups) {
                    pass.set_pipeline(&pipelines[groups as usize]);
                }
                pass.set_bind_group(0, &stage.bindings[part], &[]);
                let (x, y, z) = groups.grid(*tokens, rows, 1);
                pass.dispatch_workgroups(x, y, z);
            }
        }
        Ok(())
    }

    /// Add the results of `works` to the sums.
    fn run(&self, job: &Job<'_>, works: &[Work]) -> Result<(), EngineError> {
        let (jobs, taken) = mpsc::channel::<(usize, Target)>();
        let (done, copied) = mpsc::channel::<(usize, Result<(), EngineError>)>();
        let taken = Mutex::new(taken);
        let result = std::thread::scope(|scope| {
            for _ in 0..COPIERS {
                let (taken, done) = (&taken, done.clone());
                scope.spawn(move || loop {
                    let next = taken.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    let Ok((ticket, target)) = next else { return };
                    // SAFETY: nobody else has the stage until this work is reported.
                    let target = unsafe { std::slice::from_raw_parts_mut(target.at, target.len) };
                    if done
                        .send((ticket, job.write(&works[ticket], target)))
                        .is_err()
                    {
                        return;
                    }
                });
            }
            drop(done);
            // `jobs` ends with this call, and then the copiers do.
            self.feed(job, works, jobs, &copied)
        });
        // Every stage is free for the next layer, also after an error.
        job.device.poll(wgpu::Maintain::Wait);
        result
    }

    /// Hand out the stages, and submit each group of experts that has arrived.
    fn feed(
        &self,
        job: &Job<'_>,
        works: &[Work],
        jobs: mpsc::Sender<(usize, Target)>,
        copied: &mpsc::Receiver<(usize, Result<(), EngineError>)>,
    ) -> Result<(), EngineError> {
        let groups = works.len().div_ceil(TOGETHER);
        let tickets = |group: usize| group * TOGETHER..((group + 1) * TOGETHER).min(works.len());
        // Work `n` is always in stage `n % STAGES`.
        let hand_out = |group: usize| -> Result<(), EngineError> {
            for ticket in tickets(group) {
                let memory = &self.stages[ticket % STAGES].memory;
                let bytes = job.stage_bytes(works[ticket].tokens.len());
                jobs.send((ticket, memory.target(job.device, bytes)?))
                    .map_err(|_| stream_err("the copy threads are gone"))?;
            }
            Ok(())
        };
        for group in 0..groups.min(GROUPS) {
            hand_out(group)?;
        }
        let mut here = vec![false; works.len()];
        let mut before: Option<wgpu::SubmissionIndex> = None;
        for group in 0..groups {
            while !tickets(group).all(|ticket| here[ticket]) {
                let (ticket, result) = copied
                    .recv()
                    .map_err(|_| stream_err("the copy threads are gone"))?;
                result?;
                here[ticket] = true;
            }
            let first = tickets(group).start % STAGES;
            let stages = &self.stages[first..][..tickets(group).len()];
            let tokens: Vec<usize> = tickets(group).map(|t| works[t].tokens.len()).collect();
            let mut encoder = job.device.create_command_encoder(&Default::default());
            for (stage, &tokens) in stages.iter().zip(&tokens) {
                stage.memory.send(&mut encoder, job.stage_bytes(tokens));
            }
            let dispatched = self.dispatch(job, &mut encoder, first, &tokens);
            let index = job.queue.submit(Some(encoder.finish()));
            for stage in stages {
                stage.memory.reclaim();
            }
            dispatched?;
            // The stages of the group before this one take the next that is not
            // handed out yet.
            if let Some(before) = before.replace(index) {
                job.device
                    .poll(wgpu::Maintain::WaitForSubmissionIndex(before));
                if group - 1 + GROUPS < groups {
                    hand_out(group - 1 + GROUPS)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::host_experts::ExpertLayer;
    use loki_gguf::builder::GgufBuilder;
    use loki_gguf::{GgmlType, GgufFile};

    const EMBD: usize = 1024;
    const FF: usize = 768;
    const EXPERTS: usize = 7;
    pub(crate) const TYPES: [GgmlType; 11] = [
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ1_M,
    ];

    /// Types that only the kernels of the standard models use.
    pub(crate) const MORE_TYPES: [GgmlType; 7] = [
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
    ];

    const LAYERS: usize = 2 * TYPES.len();

    pub(crate) fn noise(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Random blocks whose half-precision scales are about 1/500.
    pub(crate) fn blocks(ty: GgmlType, seed: u64, values: usize) -> Vec<u8> {
        let len = values / ty.block_size() * ty.type_size();
        let mut bytes: Vec<u8> = noise(seed, len).iter().map(|v| v.to_bits() as u8).collect();
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            let scales: &[usize] = match ty {
                GgmlType::Q2_K => &[80, 82],
                GgmlType::Q3_K => &[108],
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
                GgmlType::Q6_K => &[208],
                GgmlType::IQ1_M => &[],
                _ => &[0],
            };
            for &at in scales {
                block[at..at + 2].copy_from_slice(&[0x11 + at as u8, 0x18]);
            }
            if ty == GgmlType::IQ1_M {
                // The scale is spread over the upper bits of four half words.
                for (at, bits) in [(49, 0x10), (51, 0x10), (53, 0x80), (55, 0x10)] {
                    block[at] = block[at] & 0x0f | bits;
                }
            }
        }
        bytes
    }

    /// Weight types of the test layers: each type alone, then mixed.
    fn types(layer: usize) -> [GgmlType; 3] {
        let step = if layer < TYPES.len() { 0 } else { 4 };
        [0, 1, 2].map(|part| TYPES[(layer + part * step) % TYPES.len()])
    }

    /// A tier with [`LAYERS`] layers.
    fn tier() -> HostExperts {
        let mut builder = GgufBuilder::new();
        builder.add_metadata("general.architecture", loki_gguf::Value::String("t".into()));
        for layer in 0..LAYERS {
            for (part, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let ty = types(layer)[part];
                let (cols, rows) = if name == "down" {
                    (FF, EMBD)
                } else {
                    (EMBD, FF)
                };
                builder.add_tensor(
                    format!("blk.{layer}.ffn_{name}_exps.weight"),
                    &[cols as u64, (rows * EXPERTS) as u64],
                    ty,
                    blocks(ty, (layer * 3 + part + 1) as u64, cols * rows * EXPERTS),
                );
            }
        }
        let gguf = Arc::new(GgufFile::from_bytes(builder.build().unwrap()).unwrap());
        let layers = (0..LAYERS)
            .map(|layer| {
                let activation = [
                    ExpertActivation::Silu,
                    ExpertActivation::SiluClamped(0.75),
                    ExpertActivation::OaiClamped,
                ][layer % 3];
                Some(ExpertLayer::split_tensors(&gguf, layer, EMBD, FF, activation).unwrap())
            })
            .collect::<Vec<_>>();
        let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
        HostExperts::new(gguf, layers, EXPERTS, 9 * slot, false)
            .unwrap()
            .unwrap()
    }

    /// Token `t` uses three experts; expert 0 serves all of them.
    fn routes(tokens: usize) -> Vec<RoutedExpert> {
        let experts = |t: usize| [0, 1 + t % 2, 3 + t * t % (EXPERTS - 3)];
        (0..tokens)
            .flat_map(|t| {
                experts(t)
                    .into_iter()
                    .enumerate()
                    .map(move |(i, expert)| RoutedExpert {
                        token: t as u32,
                        expert: expert as u32,
                        weight: 0.2 + 0.1 * i as f32 + 0.01 * t as f32,
                    })
            })
            .collect()
    }

    fn read(stream: &ExpertStream, values: usize) -> Vec<f32> {
        let bytes = values as u64 * 4;
        let staging = stream.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = stream.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(stream.sums(), 0, &staging, 0, bytes);
        stream.queue.submit(Some(encoder.finish()));
        let bytes =
            crate::gpu_headless::read_mapped_buffer(&stream.device, &staging, bytes as usize);
        let values = bytes.unwrap();
        values
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect()
    }

    #[test]
    fn both_sides_agree_for_every_weight_type() {
        let Some(gpu) = crate::gpu_headless::open() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let (device, queue) = (Arc::new(gpu.device), Arc::new(gpu.queue));
        let tier = tier();
        const MOST: usize = 70;
        let mut stream = ExpertStream::new(&device, &queue, &tier, MOST).unwrap();
        if stream.gpu.is_none() {
            eprintln!("the GPU is too small, skipped");
            return;
        }
        let rates = |cpu, bus, gpu| {
            Some(Rates {
                cpu,
                bus,
                gpu,
                overlap: false,
            })
        };
        let mut scratch = EvalScratch::default();
        for layer in 0..LAYERS {
            for (tokens, on_gpu) in [
                (MOST, rates(1.0, 0.0, 0.0)),
                (33, rates(1.0, 0.0, 1.0)),
                (5, rates(0.0, 1.0, 1.0)),
                (17, None),
            ] {
                let x = noise(100 + (layer * tokens) as u64, tokens * EMBD);
                queue.write_buffer(stream.inputs(), 0, bytemuck::cast_slice(&x));
                let routes = routes(tokens);
                let mut want = vec![0.0; x.len()];
                tier.evaluate(layer, &x, &routes, &mut want, &mut scratch)
                    .unwrap();
                stream.gpu.as_mut().unwrap().rates = on_gpu;
                stream.evaluate(&tier, layer, &x, &routes).unwrap();
                let got = read(&stream, x.len());
                // The CPU rounds activations to 16 bits when many tokens share an expert.
                let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                assert!(size > 1e-3, "layer {layer}: nothing to compare");
                for (index, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (got - want).abs() <= 3e-4 * size,
                        "{:?}, {tokens} tokens, value {index}: {got} instead of {want}",
                        types(layer),
                    );
                }
            }
        }
    }

    #[test]
    fn buffers_shrink_until_they_fit() {
        let room = |most: usize| {
            move |tokens: usize| match tokens {
                _ if tokens <= most => Ok(tokens),
                _ => Err(stream_err("no memory")),
            }
        };
        let get = |most: usize| OnDemand::default().get(128, 2048, room(most)).copied();
        assert_eq!(get(4096), Some(2048));
        assert_eq!(get(2047), Some(512));
        assert_eq!(get(128), Some(128));
        assert_eq!(get(127), None);
        // Neither success nor failure is tried twice.
        let mut made = OnDemand::default();
        assert!(made.get(128, 2048, room(0)).is_none());
        assert!(made.get(128, 2048, room(4096)).is_none());
        let mut made = OnDemand::default();
        assert_eq!(made.get(128, 2048, room(600)), Some(&mut 512));
        assert_eq!(made.get(128, 2048, room(4096)), Some(&mut 512));
    }

    /// Speeds of the parts for experts of the size that large models have.
    #[test]
    #[ignore = "a measurement, needs a fast GPU"]
    fn stream_speed() {
        const EMBD: usize = 4096;
        const FF: usize = 2048;
        const EXPERTS: usize = 12;
        const MOST: usize = 256;
        use GgmlType as T;
        let mixes = [
            [T::IQ3_XXS, T::IQ3_XXS, T::IQ4_XS],
            [T::Q3_K, T::Q3_K, T::Q4_K],
            [T::Q8_0; 3],
            [T::Q4_K; 3],
            [T::IQ4_XS; 3],
            [T::IQ1_M, T::IQ1_M, T::IQ2_XXS],
        ];
        let gpu = crate::gpu_headless::open().unwrap();
        let (device, queue) = (Arc::new(gpu.device), Arc::new(gpu.queue));
        for mix in mixes {
            let mut builder = GgufBuilder::new();
            builder.add_metadata("general.architecture", loki_gguf::Value::String("t".into()));
            for (part, name) in ["gate", "up", "down"].into_iter().enumerate() {
                let ty = mix[part];
                let (cols, rows) = if part == 2 { (FF, EMBD) } else { (EMBD, FF) };
                let one = blocks(ty, part as u64 + 1, cols * rows);
                builder.add_tensor(
                    format!("blk.0.ffn_{name}_exps.weight"),
                    &[cols as u64, (rows * EXPERTS) as u64],
                    ty,
                    one.repeat(EXPERTS),
                );
            }
            let gguf = Arc::new(GgufFile::from_bytes(builder.build().unwrap()).unwrap());
            let layer =
                ExpertLayer::split_tensors(&gguf, 0, EMBD, FF, ExpertActivation::Silu).unwrap();
            let layers = vec![Some(layer)];
            let slot = HostExperts::min_budget_bytes(&gguf, &layers).unwrap();
            let host = HostExperts::new(gguf, layers, EXPERTS, 14 * slot, true)
                .unwrap()
                .unwrap();
            let mut stream = ExpertStream::new(&device, &queue, &host, MOST).unwrap();
            let gpu = stream.gpu.as_mut().unwrap();
            let (shapes, activation) = host.shape(0).unwrap();
            let job = Job {
                device: &device,
                queue: &queue,
                host: &host,
                layer: 0,
                shapes,
                activation,
            };
            gpu.prepare(&job).unwrap();
            let bytes = job.offsets()[3] as f64;
            let work = |expert: usize, tokens: usize| Work {
                expert: expert as u32,
                tokens: (0..tokens as u32).map(|t| (t, 1.0)).collect(),
            };
            let works: Vec<Work> = (0..EXPERTS).map(|e| work(e, 16)).collect();
            gpu.run(&job, &works).unwrap();
            let time = |f: &mut dyn FnMut()| {
                (0..5)
                    .map(|_| {
                        let start = Instant::now();
                        f();
                        start.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min)
            };
            let submit = |record: &dyn Fn(&mut wgpu::CommandEncoder)| {
                let mut encoder = device.create_command_encoder(&Default::default());
                record(&mut encoder);
                queue.submit(Some(encoder.finish()));
                device.poll(wgpu::Maintain::Wait);
            };
            let mut line = format!("{mix:?} {:.1} MiB:", bytes / 1048576.0);
            let mut expert = 0;
            let copy = time(&mut || {
                for stage in &gpu.stages {
                    let len = job.stage_bytes(16);
                    let target = stage.memory.target(&device, len).unwrap();
                    let target = unsafe { std::slice::from_raw_parts_mut(target.at, target.len) };
                    job.write(&works[expert % EXPERTS], target).unwrap();
                    expert += 1;
                }
            });
            line += &format!(" copy {:.1} GB/s,", STAGES as f64 * bytes / copy * 1e-9);
            for tokens in [16, 32, 64, 128, 256] {
                submit(&|encoder| {
                    for stage in &gpu.stages {
                        let len = job.stage_bytes(tokens);
                        let target = stage.memory.target(&device, len).unwrap();
                        let target =
                            unsafe { std::slice::from_raw_parts_mut(target.at, target.len) };
                        job.write(&work(0, tokens), target).unwrap();
                        stage.memory.send(encoder, len);
                    }
                });
                let spent = time(&mut || {
                    submit(&|encoder| {
                        for group in 0..GROUPS {
                            gpu.dispatch(&job, encoder, group * TOGETHER, &[tokens; TOGETHER])
                                .unwrap();
                        }
                    })
                });
                for stage in &gpu.stages {
                    stage.memory.reclaim();
                }
                let products = (3 * EMBD * FF * tokens * STAGES) as f64;
                line += &format!(" {tokens}: {:.2}", products / spent * 1e-12);
            }
            line += " T/s, all";
            for tokens in [32, 64, 128, 256] {
                let works: Vec<Work> = (0..48).map(|e| work(e % EXPERTS, tokens)).collect();
                let spent = time(&mut || gpu.run(&job, &works).unwrap());
                line += &format!(" {tokens}: {:.2} ms", spent / 48.0 * 1e3);
            }
            eprintln!("{line}");
        }
    }

    #[test]
    fn work_goes_to_the_side_that_is_faster() {
        let tokens = [400, 300, 200, 100, 50, 20, 5, 1];
        let rates = |bus, gpu| Rates {
            cpu: 1e-12,
            bus,
            gpu,
            overlap: true,
        };
        let cost = Cost {
            products: 25e6,
            bytes: 10e6,
        };
        let split = |rates: Rates| rates.split(&tokens, cost).0;
        // A bus that is too slow, a GPU that costs nothing, and something between.
        assert_eq!(split(rates(1.0, 0.0)), 0);
        assert_eq!(split(rates(0.0, 0.0)), tokens.len());
        let some = split(rates(4e-11, 2e-13));
        assert!((1..tokens.len()).contains(&some), "{some}");
    }
}
