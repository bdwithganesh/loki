//! Headless compute-device helper for tests, benchmark examples, and tools.
//!
//! This opens the best available non-CPU wgpu adapter without creating weights or a surface.
//! Adapter preference mirrors the inference backend in [`crate::gpu`]: discrete > integrated >
//! virtual > other, software/CPU adapters are excluded, and `LOKI_GPU_ADAPTER=<substring>`
//! filters by adapter name. Tests treat [`open`] returning `None` as "no GPU available" and
//! skip, so `cargo test` still passes on machines without a usable adapter.

/// A headless wgpu device/queue pair plus identifying adapter strings.
pub struct HeadlessGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
    pub device_type: String,
}

impl HeadlessGpu {
    /// One-line adapter description, e.g. `NVIDIA GeForce RTX 4080 (Vulkan, DiscreteGpu)`.
    pub fn label(&self) -> String {
        format!(
            "{} ({}, {})",
            self.adapter_name, self.backend, self.device_type
        )
    }
}

/// Open the highest-ranked available adapter and request a device with its native limits.
///
/// Returns `None` when wgpu exposes no non-CPU adapter or every `request_device` fails.
pub fn open() -> Option<HeadlessGpu> {
    open_inner(None)
}

/// Like [`open`], but request the device with explicit `required_limits` (for example
/// `wgpu::Limits::default()` to exercise code paths that depend on conservative device limits).
pub fn open_with_limits(required_limits: wgpu::Limits) -> Option<HeadlessGpu> {
    open_inner(Some(required_limits))
}

fn open_inner(required_limits: Option<wgpu::Limits>) -> Option<HeadlessGpu> {
    // Serialize device creation with `GpuShared::new` and other tests so many
    // concurrent engine initializations do not race driver request_device.
    let _init_guard = crate::gpu::GPU_DEVICE_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for (adapter, info) in crate::gpu::ranked_adapters() {
        let limits = required_limits.clone().unwrap_or_else(|| adapter.limits());
        let requested = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("loki-headless"),
                required_features: crate::gpu_cores::features(&adapter),
                required_limits: limits,
            },
            None,
        ));
        match requested {
            Ok((device, queue)) => {
                return Some(HeadlessGpu {
                    device,
                    queue,
                    adapter_name: info.name,
                    backend: format!("{:?}", info.backend),
                    device_type: format!("{:?}", info.device_type),
                });
            }
            Err(e) => {
                eprintln!(
                    "loki-headless: request_device failed on {} ({:?}): {e}",
                    info.name, info.backend
                );
            }
        }
    }
    None
}

/// Map a read-only staging buffer range, block until it is available, and return a copy of the
/// mapped bytes. The buffer is unmapped again before returning.
pub(crate) fn read_mapped_buffer(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<u8>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let slice = buffer.slice(..len as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    let res = rx
        .recv()
        .map_err(|_| "GPU buffer map callback dropped".to_string())?;
    res.map_err(|e| format!("GPU buffer map failed: {e}"))?;
    let data = {
        let view = slice.get_mapped_range();
        view.to_vec()
    };
    buffer.unmap();
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x -> x * M + A`, `times` times.
    fn iterate(x: u32, mut times: u64) -> u32 {
        let (mut factor, mut summand) = (1u32, 0u32);
        let (mut f, mut s) = (1_664_525u32, 1_013_904_223u32);
        while times > 0 {
            if times & 1 == 1 {
                (factor, summand) = (
                    factor.wrapping_mul(f),
                    summand.wrapping_mul(f).wrapping_add(s),
                );
            }
            (f, s) = (f.wrapping_mul(f), s.wrapping_mul(f).wrapping_add(s));
            times >>= 1;
        }
        x.wrapping_mul(factor).wrapping_add(summand)
    }

    /// Slow GPUs need long for a chunk of a prompt. `wgpu` used to give up waiting after
    /// five seconds and handed out buffers that the GPU had not written yet.
    #[test]
    #[ignore = "keeps the GPU busy for more than six seconds"]
    fn results_that_take_long_are_complete() {
        let Some(HeadlessGpu { device, queue, .. }) = open() else {
            eprintln!("no GPU, skipped");
            return;
        };
        const COUNT: usize = 1 << 16;
        let source = "
@group(0) @binding(0) var<storage, read_write> X: array<u32>;
@group(0) @binding(1) var<uniform> TIMES: vec4<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x = X[id.x];
    for (var i = 0u; i < TIMES.x; i++) { x = x * 1664525u + 1013904223u; }
    X[id.x] = x;
}";
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        let size = COUNT as u64 * 4;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let values = buffer(size, storage);
        let params = buffer(16, wgpu::BufferUsages::UNIFORM);
        let staging = buffer(size, wgpu::BufferUsages::MAP_READ);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[&values, &params]
                .map(|b| b.as_entire_binding())
                .into_iter()
                .zip(0..)
                .map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource })
                .collect::<Vec<_>>(),
        });
        let submit = |read: bool| {
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(COUNT as u32 / 256, 1, 1);
            }
            if read {
                encoder.copy_buffer_to_buffer(&values, 0, &staging, 0, size);
            }
            queue.submit(Some(encoder.finish()));
        };
        // Until one submission takes a tenth of a second.
        let (mut times, mut total) = (1u32 << 10, 0u64);
        let seconds = loop {
            queue.write_buffer(&params, 0, bytemuck::cast_slice(&[times, 0, 0, 0]));
            submit(false);
            total += u64::from(times);
            let start = std::time::Instant::now();
            let _ = device.poll(wgpu::Maintain::Wait);
            let seconds = start.elapsed().as_secs_f64();
            if seconds > 0.1 {
                break seconds;
            }
            times *= 2;
        };
        let count = (6.5 / seconds).ceil() as u64;
        for i in 1..=count {
            submit(i == count);
        }
        total += count * u64::from(times);
        let start = std::time::Instant::now();
        let got = read_mapped_buffer(&device, &staging, size as usize).unwrap();
        eprintln!("waited for {:.1} s", start.elapsed().as_secs_f64());
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&got),
            [iterate(0, total); COUNT]
        );
    }
}
