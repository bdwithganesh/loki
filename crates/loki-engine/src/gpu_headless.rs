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
                required_features: wgpu::Features::empty(),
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
