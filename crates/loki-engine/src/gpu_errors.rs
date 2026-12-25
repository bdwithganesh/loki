//! Errors of the GPU driver as values. Without this, `wgpu` ends the program at the first one.
//!
//! The scopes that catch them belong to the device, not to a thread. If two threads open and
//! close theirs at the same time, one is told of the error of the other, and the other goes on
//! with a buffer that does not exist. So one thread has a turn at a time; the scopes that it
//! opens inside of its own are fine.

use parking_lot::{const_reentrant_mutex, ReentrantMutex, ReentrantMutexGuard};

static TURN: ReentrantMutex<()> = const_reentrant_mutex(());

/// While this is held, no other thread opens an [`ErrorScope`].
pub(crate) type Turn = ReentrantMutexGuard<'static, ()>;

/// Wait until no other thread has an open [`ErrorScope`].
pub(crate) fn turn() -> Turn {
    TURN.lock()
}

/// What went wrong while an [`ErrorScope`] was open: at least one of the two.
#[derive(Debug)]
pub(crate) struct GpuErrors {
    pub(crate) oom: Option<wgpu::Error>,
    pub(crate) validation: Option<wgpu::Error>,
}

impl std::fmt::Display for GpuErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.oom.as_ref().or(self.validation.as_ref()) {
            Some(error) => error.fmt(f),
            None => f.write_str("unknown GPU error"),
        }
    }
}

/// Catches the errors of a device until it is finished or dropped.
pub(crate) struct ErrorScope<'a> {
    device: &'a wgpu::Device,
    is_open: bool,
    _turn: Option<Turn>,
}

impl<'a> ErrorScope<'a> {
    pub(crate) fn new(device: &'a wgpu::Device) -> Self {
        Self::open(device, Some(turn()))
    }

    /// Without a turn, for a device that no other thread uses at the same time.
    pub(crate) fn alone(device: &'a wgpu::Device) -> Self {
        Self::open(device, None)
    }

    fn open(device: &'a wgpu::Device, turn: Option<Turn>) -> Self {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        Self {
            device,
            is_open: true,
            _turn: turn,
        }
    }

    pub(crate) fn finish(mut self) -> Result<(), GpuErrors> {
        let errors = self.close();
        if errors.oom.is_none() && errors.validation.is_none() {
            return Ok(());
        }
        Err(errors)
    }

    fn close(&mut self) -> GpuErrors {
        self.is_open = false;
        GpuErrors {
            oom: pollster::block_on(self.device.pop_error_scope()),
            validation: pollster::block_on(self.device.pop_error_scope()),
        }
    }
}

impl Drop for ErrorScope<'_> {
    fn drop(&mut self) {
        if self.is_open {
            self.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No device accepts a buffer that is for nothing.
    const WRONG: wgpu::BufferUsages = wgpu::BufferUsages::empty();

    fn buffer(device: &wgpu::Device, usage: wgpu::BufferUsages) {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-test-errors"),
            size: 16,
            usage,
            mapped_at_creation: false,
        });
    }

    #[test]
    fn threads_are_only_told_of_their_own_errors() {
        // A device of its own: the scopes would also catch errors of other tests.
        let Some(gpu) = crate::gpu_headless::open() else {
            eprintln!("skipping threads_are_only_told_of_their_own_errors: no GPU adapter");
            return;
        };
        let device = &gpu.device;
        std::thread::scope(|threads| {
            for thread in 0..4 {
                threads.spawn(move || {
                    for _ in 0..200 {
                        let outer = ErrorScope::new(device);
                        let inner = ErrorScope::new(device);
                        let is_wrong = thread % 2 == 0;
                        let right = wgpu::BufferUsages::STORAGE;
                        buffer(device, if is_wrong { WRONG } else { right });
                        assert_eq!(inner.finish().is_err(), is_wrong);
                        assert!(outer.finish().is_ok());
                    }
                });
            }
        });
        // One that is given up, as by `?`, leaves nothing open.
        drop(ErrorScope::new(device));
        let scope = ErrorScope::new(device);
        buffer(device, WRONG);
        let errors = scope.finish().unwrap_err();
        assert!(errors.validation.is_some() && !errors.to_string().is_empty());
    }
}
