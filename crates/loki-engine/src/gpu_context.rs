//! Memory for contexts that outgrow the attention cache reserved at load time.
//!
//! Models may be trained on a million tokens, but a cache for all of them would
//! take the memory that makes short chats fast. Runners therefore start with a
//! cache of moderate size in VRAM. A conversation that outgrows it moves to
//! larger buffers in host-visible memory, which the kernels read in place over
//! PCIe, and gives them back when the next conversation starts.

use std::collections::VecDeque;

use crate::context::{gib, require_host_memory};
use crate::gpu_errors::{turn, ErrorScope, Turn};
use crate::EngineError;

/// The command buffers of a pass over many layers that wait in the queue of the GPU.
///
/// It should never have to wait for the next one. But Windows resets a GPU after two
/// seconds, and what counts is all the work in the queue: a long prompt that fills it
/// fails even if every command buffer takes only milliseconds.
#[derive(Default)]
pub(crate) struct InFlight(VecDeque<wgpu::SubmissionIndex>);

impl InFlight {
    const MOST: usize = 4;

    /// Add the last submission. Waits for an earlier one if there are too many.
    pub(crate) fn push(&mut self, device: &wgpu::Device, submission: wgpu::SubmissionIndex) {
        self.0.push_back(submission);
        if self.0.len() > Self::MOST {
            if let Some(first) = self.0.pop_front() {
                let _ = device.poll(wgpu::Maintain::WaitForSubmissionIndex(first));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Vram,
    /// Host memory that the GPU reads in place.
    Host,
}

/// Video memory that growing contexts leave free: for the driver, copies of conversations
/// and what other programs want to draw.
const SPARE_BYTES: u64 = 768 << 20;

/// Replaces the buffers of one runner by smaller or larger ones.
pub(crate) struct Resize<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    _turn: Turn,
}

impl<'a> Resize<'a> {
    pub(crate) fn begin(device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self {
            device,
            queue,
            _turn: turn(),
        }
    }

    /// Where an attention cache of `bytes` goes for which no memory is reserved: video
    /// memory, as long as enough of it stays free for others.
    pub(crate) fn place(&self, bytes: u64) -> Placement {
        match crate::gpu_memory::left(self.device) {
            Some(left) if left >= bytes + SPARE_BYTES => Placement::Vram,
            _ => Placement::Host,
        }
    }

    /// A storage buffer of `bytes`, or an error that says how much is missing.
    pub(crate) fn allocate(
        &self,
        label: &str,
        bytes: u64,
        placement: Placement,
    ) -> Result<wgpu::Buffer, EngineError> {
        let usage = match placement {
            Placement::Vram => wgpu::BufferUsages::empty(),
            Placement::Host => wgpu::BufferUsages::MAP_WRITE,
        };
        self.allocate_for(label, bytes, usage)
    }

    /// [`Self::allocate`] for more than storage and copies.
    pub(crate) fn allocate_for(
        &self,
        label: &str,
        bytes: u64,
        more: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, EngineError> {
        use wgpu::BufferUsages as Usage;
        let bytes = bytes.max(16).next_multiple_of(16);
        let limits = self.device.limits();
        let largest = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size as u64);
        if bytes > largest {
            return Err(EngineError::ContextMemory(format!(
                "a buffer of {} exceeds the GPU's limit of {}",
                gib(bytes),
                gib(largest)
            )));
        }
        let usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST | more;
        if usage.contains(Usage::MAP_WRITE) {
            if !self
                .device
                .features()
                .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
            {
                return Err(EngineError::ContextMemory(
                    "this GPU cannot read an attention cache from main memory".into(),
                ));
            }
            require_host_memory(bytes)?;
        }
        self.create(label, bytes, usage)
    }

    fn create(
        &self,
        label: &str,
        bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, EngineError> {
        let scope = ErrorScope::new(self.device);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage,
            mapped_at_creation: false,
        });
        match scope.finish() {
            Ok(()) => Ok(buffer),
            Err(error) => Err(EngineError::ContextMemory(format!(
                "the GPU driver refused {}: {error}",
                gib(bytes)
            ))),
        }
    }

    /// A buffer of `bytes` for reading results.
    pub(crate) fn readback(&self, bytes: u64) -> Result<wgpu::Buffer, EngineError> {
        if bytes > self.device.limits().max_buffer_size {
            return Err(EngineError::ContextMemory(format!(
                "a copy of {} exceeds the GPU's limit",
                gib(bytes)
            )));
        }
        self.create("loki-copy-out", bytes, {
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST
        })
    }

    /// Replace `buffer` by one of `bytes` that starts with the `keep` first bytes
    /// of the old one.
    pub(crate) fn replace(
        &self,
        buffer: &mut wgpu::Buffer,
        label: &str,
        bytes: u64,
        keep: u64,
        placement: Placement,
    ) -> Result<(), EngineError> {
        let new = self.allocate(label, bytes, placement)?;
        let keep = keep.next_multiple_of(4).min(buffer.size()).min(new.size());
        if keep > 0 {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            encoder.copy_buffer_to_buffer(buffer, 0, &new, 0, keep);
            self.queue.submit(Some(encoder.finish()));
        }
        *buffer = new;
        Ok(())
    }

    /// Wait for the copies and return the replaced buffers to the driver.
    pub(crate) fn release_replaced(&self) {
        let _ = self.device.poll(wgpu::Maintain::Wait);
    }
}
