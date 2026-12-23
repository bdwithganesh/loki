//! Keeps GPU clocks up while a model alternates between GPU bursts and CPU
//! work.
//!
//! Layers that wait for the CPU leave the GPU idle for a millisecond at a time.
//! Drivers answer such a load by lowering the clocks: an RTX 4080 running a
//! host-tier model settles at 500-800 MHz and half its memory clock, which makes
//! every GPU burst several times slower than the kernels allow. While a
//! [`Awake`] guard lives, a helper thread fills the gaps with very short
//! dispatches on one workgroup.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> sink: array<u32>;
@compute @workgroup_size(1)
fn main() {
    var x = sink[0] | 1u;
    for (var i: u32 = 0u; i < ITERATIONSu; i = i + 1u) {
        x = x * 1664525u + 1013904223u;
    }
    sink[0] = x;
}
"#;
/// Set to `0` to let the GPU drop its clocks during CPU phases, which saves
/// about 40 W and costs up to a third of the decode speed.
const DISABLE_VAR: &str = "LOKI_GPU_AWAKE";
/// Loop length of one filler dispatch, about 15 us at full clocks.
const ITERATIONS: u32 = 8_000;

struct State {
    /// Number of live guards, and whether the helper should exit.
    control: Mutex<(usize, bool)>,
    changed: Condvar,
}

pub(crate) struct GpuKeepAwake {
    state: Arc<State>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Keeps the GPU busy until dropped.
pub(crate) struct Awake<'a>(&'a State);

impl GpuKeepAwake {
    /// `None` when disabled through the environment or without a helper thread.
    pub(crate) fn new(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> Option<Self> {
        if std::env::var_os(DISABLE_VAR).is_some_and(|value| value == "0") {
            return None;
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-gpu-awake"),
            source: wgpu::ShaderSource::Wgsl(
                SHADER.replace("ITERATIONS", &ITERATIONS.to_string()).into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("loki-gpu-awake"),
            layout: None,
            module: &module,
            entry_point: "main",
            compilation_options: Default::default(),
        });
        let sink = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-gpu-awake"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-gpu-awake"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sink.as_entire_binding(),
            }],
        });
        let state = Arc::new(State {
            control: Mutex::new((0, false)),
            changed: Condvar::new(),
        });
        let (helper, device, queue) = (Arc::clone(&state), Arc::clone(device), Arc::clone(queue));
        let thread = std::thread::Builder::new()
            .name("loki-gpu-awake".into())
            .spawn(move || {
                while helper.wait_for_guard() {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&pipeline);
                        pass.set_bind_group(0, &bindings, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    queue.submit(Some(encoder.finish()));
                    let done = Arc::new(AtomicBool::new(false));
                    let signal = Arc::clone(&done);
                    queue.on_submitted_work_done(move || signal.store(true, Ordering::Release));
                    // Polling instead of waiting: a blocking wait would hold a
                    // lock that the model's own submissions need.
                    while !done.load(Ordering::Acquire) {
                        let _ = device.poll(wgpu::Maintain::Poll);
                        for _ in 0..64 {
                            std::hint::spin_loop();
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            state,
            thread: Some(thread),
        })
    }

    pub(crate) fn hold(&self) -> Awake<'_> {
        self.state.lock().0 += 1;
        self.state.changed.notify_all();
        Awake(&self.state)
    }
}

impl State {
    fn lock(&self) -> std::sync::MutexGuard<'_, (usize, bool)> {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Block until a guard is held; `false` when the helper should exit.
    fn wait_for_guard(&self) -> bool {
        let mut control = self.lock();
        while control.0 == 0 && !control.1 {
            control = self
                .changed
                .wait(control)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        !control.1
    }
}

impl Drop for Awake<'_> {
    fn drop(&mut self) {
        self.0.lock().0 -= 1;
    }
}

impl Drop for GpuKeepAwake {
    fn drop(&mut self) {
        self.state.lock().1 = true;
        self.state.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_runs_only_while_held_and_stops_on_drop() {
        if !crate::gpu::gpu_test_available() {
            eprintln!("skipping helper_runs_only_while_held_and_stops_on_drop: no GPU adapter");
            return;
        }
        let (_, device, queue) = crate::gpu::test_shared_device().unwrap();
        let Some(awake) = GpuKeepAwake::new(&device, &queue) else {
            return;
        };
        {
            let _outer = awake.hold();
            let _inner = awake.hold();
            assert_eq!(awake.state.lock().0, 2);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(awake.state.lock().0, 0);
        // Joins the helper, idle or busy.
        std::mem::forget(awake.hold());
        drop(awake);
    }
}
