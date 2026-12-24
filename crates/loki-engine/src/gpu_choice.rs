//! Whether a GPU without memory of its own is worth using.
//!
//! A graphics card is always the better choice. The GPU inside a processor reads the
//! same memory as the cores next to it, and what remains is which of the two computes
//! faster: a GPU with two compute units generates tokens at a fifth of the speed of
//! sixteen cores with AVX-512, while the one of a chip that is mostly GPU is far ahead.
//! `--device auto` therefore lets both multiply the same matrix before it decides.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, OnceLock};
use std::time::{Duration, Instant};

use loki_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::cpu_products::{multiply, Inputs};
use crate::forward::MatView;
use crate::gpu_gemm::{dense, kind, DenseParams, Groups};

const ROWS: usize = 1024;
const COLS: usize = 2048;
const TOKENS: usize = 64;
const PRODUCTS: f64 = (ROWS * COLS * TOKENS) as f64;
/// Long enough for both to raise their clocks.
const TIME: Duration = Duration::from_millis(80);
/// A GPU that needs longer for a single product is of no use. Virtual ones take minutes.
const LIMIT: Duration = Duration::from_secs(2);

const BINDINGS: &str = "
@group(0) @binding(1) var<storage, read> B0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;
var<private> TABLES: array<u32, 2>;
";

/// The reason to leave the GPU alone, measured once per process. `None` if it is a
/// graphics card, if it is faster than the processor, or if there is none.
pub fn slower_than_the_processor() -> Option<&'static str> {
    static ANSWER: OnceLock<Option<String>> = OnceLock::new();
    let answer = ANSWER.get_or_init(|| {
        let (adapter, info) = crate::gpu::pick_adapter().ok()?;
        if adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu {
            return None;
        }
        let weights = weights();
        let gpu = match gpu_speed(&adapter, &weights) {
            Ok(speed) => speed,
            Err(problem) => {
                return Some(format!(
                    "{} {problem}; --device gpu uses it anyway",
                    info.name
                ))
            }
        };
        let cpu = cpu_speed(&weights)?;
        (cpu > gpu).then(|| {
            format!(
                "the processor computes {:.1} times as fast as {}, which has no memory of its own; \
                 --device gpu uses it anyway",
                cpu / gpu,
                info.name
            )
        })
    });
    answer.as_deref()
}

/// The reason why the GPU cannot run the kernels of the models that have an engine of
/// their own. The compiler of Direct3D 12 rejects some of them.
pub fn lacks_an_interface() -> Option<&'static str> {
    static ANSWER: OnceLock<Option<String>> = OnceLock::new();
    let answer = ANSWER.get_or_init(|| {
        let (_, info) = crate::gpu::pick_adapter().ok()?;
        (info.backend == "Dx12").then(|| {
            format!(
                "this model needs Vulkan or Metal, and {} only offers Direct3D 12; a current \
                 driver from the maker of the GPU usually adds Vulkan",
                info.name
            )
        })
    });
    answer.as_deref()
}

/// A `Q4_K` matrix that no GPU can compress. Its values do not matter.
fn weights() -> Vec<u8> {
    let row = COLS / GgmlType::Q4_K.block_size() * GgmlType::Q4_K.type_size();
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    (0..ROWS * row).map(|_| next()).collect()
}

/// Products per second at the best of the times that `run` returns.
fn best(mut run: impl FnMut() -> Option<Duration>) -> Option<f64> {
    let start = Instant::now();
    let mut best = Duration::MAX;
    while start.elapsed() < TIME {
        best = best.min(run()?);
    }
    Some(PRODUCTS / best.as_secs_f64())
}

fn cpu_speed(weights: &[u8]) -> Option<f64> {
    let matrix = MatView {
        bytes: weights,
        rows: ROWS,
        cols: COLS,
        ty: GgmlType::Q4_K,
        row_bytes: weights.len() / ROWS,
    };
    let mut inputs = Inputs::default();
    inputs.prepare(&[matrix], TOKENS);
    for token in 0..TOKENS {
        // SAFETY: there is no other thread.
        unsafe { inputs.set(token, &[0.5; COLS]) };
    }
    let mut out = vec![0.0; ROWS * TOKENS];
    best(|| {
        let start = Instant::now();
        multiply(&mut [(matrix, &mut out)], &inputs).ok()?;
        Some(start.elapsed())
    })
}

/// Products per second, or what is wrong with the GPU.
fn gpu_speed(adapter: &wgpu::Adapter, weights: &[u8]) -> Result<f64, &'static str> {
    // `wgpu` panics if the GPU gives up.
    catch_unwind(AssertUnwindSafe(|| measure_gpu(adapter, weights)))
        .unwrap_or(None)
        .ok_or("failed to multiply a matrix in time")
}

fn measure_gpu(adapter: &wgpu::Adapter, weights: &[u8]) -> Option<f64> {
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("loki-choice"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&descriptor, None)).ok()?;
    let groups = Groups::of(ROWS, TOKENS);
    let source = dense(kind(GgmlType::Q4_K)?, groups, BINDINGS);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("loki-choice"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("loki-choice"),
        layout: None,
        module: &module,
        entry_point: "dense",
        compilation_options: Default::default(),
    });
    let params = DenseParams {
        rows: ROWS as u32,
        cols: COLS as u32,
        weights: 0,
        x: 0,
        y: 0,
        x_step: COLS as u32,
        y_step: ROWS as u32,
        tokens: TOKENS as u32,
        head_words: 0,
        padding: [0; 3],
    };
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-choice"),
            contents,
            usage,
        })
    };
    let storage = wgpu::BufferUsages::STORAGE;
    let floats = |count: usize| buffer(bytemuck::cast_slice(&vec![0.5f32; count]), storage);
    let buffers = [
        buffer(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM),
        buffer(weights, storage),
        floats(TOKENS * COLS),
        floats(TOKENS * ROWS),
    ];
    let entries: Vec<_> = (0..)
        .zip(&buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("loki-choice"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    // Several products per submission, because a GPU is not used for single ones either,
    // but not on one that needs long for the first.
    const MOST: u32 = 8;
    const LONG: Duration = Duration::from_millis(10);
    let mut times = 1;
    let (x, y, z) = groups.grid(TOKENS, ROWS, 1);
    let speed = best(|| {
        let mut encoder = device.create_command_encoder(&Default::default());
        for _ in 0..times {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
        let start = Instant::now();
        queue.submit(Some(encoder.finish()));
        let (done, finished) = mpsc::channel();
        queue.on_submitted_work_done(move || {
            let _ = done.send(());
        });
        while finished.try_recv().is_err() {
            if start.elapsed() > LIMIT {
                return None;
            }
            let _ = device.poll(wgpu::Maintain::Poll);
        }
        let one = start.elapsed() / times;
        if one < LONG {
            times = MOST;
        }
        Some(one)
    });
    if speed.is_none() {
        // Dropping it would wait for the GPU.
        std::mem::forget(device);
    }
    speed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_processors_can_be_measured() {
        let weights = weights();
        let cpu = cpu_speed(&weights).unwrap();
        assert!(cpu.is_finite() && cpu > 0.0);
        let Ok((adapter, info)) = crate::gpu::pick_adapter() else {
            eprintln!("no GPU, skipped");
            return;
        };
        let gpu = match gpu_speed(&adapter, &weights) {
            Ok(speed) => speed,
            // Such as the virtual GPU of a macOS runner.
            Err(problem) if info.device_type != "DiscreteGpu" => {
                eprintln!("{} {problem}", info.name);
                return;
            }
            Err(problem) => panic!("{} {problem}", info.name),
        };
        assert!(gpu.is_finite() && gpu > 0.0);
        eprintln!(
            "processor {:.3} T/s, {} {:.3} T/s",
            cpu / 1e12,
            info.name,
            gpu / 1e12
        );
    }
}
