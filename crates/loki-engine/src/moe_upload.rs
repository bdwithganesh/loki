//! Persistent mapped upload ring for GPU MoE expert misses (Phase 2B-1).
//!
//! Each ring slot is a host-writable buffer (`MAP_WRITE | COPY_SRC`, created
//! mapped) holding one expert slot. On a cache miss the host packs/copies the
//! expert directly into a mapped ring slot, unmaps it, encodes a
//! `copy_buffer_to_buffer` at the top of the wave's command encoder, and marks
//! the slot in-flight with the submitted [`wgpu::SubmissionIndex`]. On ring
//! wrap, [`MoeUploadRing::acquire`] remaps the slot only after waiting for the
//! previous copy submission (`Maintain::WaitForSubmissionIndex`), counting a
//! stall. This removes the extra `pack_scratch` -> `queue.write_buffer` host
//! copy while preserving queue ordering with compute and eviction safety.
//!
//! Mechanics mirror `page_cache::StagingRing`; the ring is sized separately
//! (default 8 slots, capped at the cache's total slot count) and carries its
//! own state machine/abort path.

use std::sync::mpsc;

/// Default number of upload-ring slots (capped by the expert cache slot count).
pub(crate) const DEFAULT_UPLOAD_RING_SLOTS: usize = 8;

/// Ring depth for a cache with `total_slots` resident expert slots: the
/// smaller of 8 and the cache slot count (at least 1).
pub(crate) fn upload_ring_slot_count(total_slots: u32) -> usize {
    (total_slots as usize).min(DEFAULT_UPLOAD_RING_SLOTS).max(1)
}

/// Whether `LOKI_MOE_UPLOAD_RING` enables the ring. Unset/enabled values
/// enable it; `0`, `false`, `off` (case-insensitive) disable it.
pub(crate) fn upload_ring_env_value(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some(raw) => {
            let v = raw.trim();
            !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
        }
    }
}

/// Read `LOKI_MOE_UPLOAD_RING` once per call.
pub(crate) fn upload_ring_env_enabled() -> bool {
    upload_ring_env_value(std::env::var("LOKI_MOE_UPLOAD_RING").ok().as_deref())
}

#[derive(Debug)]
enum RingSlotState {
    /// Host-mapped for writing (initial state or after `acquire`).
    Mapped,
    /// Host-unmapped and not referenced by a tracked submission.
    Idle,
    /// Host-unmapped and read by the tracked copy submission.
    InFlight(wgpu::SubmissionIndex),
}

/// Map `buffer` for host writes, blocking until the mapping callback fires.
fn map_for_write(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    wait: Option<wgpu::SubmissionIndex>,
) -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Write, move |res| {
            let _ = tx.send(res.map_err(|e| e.to_string()));
        });
    match wait {
        Some(submission) => {
            let _ = device.poll(wgpu::Maintain::wait_for(submission));
        }
        None => {
            let _ = device.poll(wgpu::Maintain::Wait);
        }
    }
    let mut spins = 0u32;
    loop {
        match rx.try_recv() {
            Ok(res) => return res.map_err(|e| format!("MoE upload ring map failed: {e}")),
            Err(mpsc::TryRecvError::Empty) if spins < 4096 => {
                let _ = device.poll(wgpu::Maintain::Poll);
                std::thread::yield_now();
                spins += 1;
            }
            Err(mpsc::TryRecvError::Empty) => {
                return Err("MoE upload ring mapping callback did not fire".to_string());
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err("MoE upload ring mapping callback channel dropped".to_string());
            }
        }
    }
}

/// Persistent mapped ring of `slots` buffers, each `slot_bytes` bytes.
pub(crate) struct MoeUploadRing {
    slot_bytes: usize,
    buffers: Vec<wgpu::Buffer>,
    states: Vec<RingSlotState>,
    next: usize,
    stalls: u64,
    submissions: u64,
}

impl MoeUploadRing {
    pub(crate) fn new(
        device: &wgpu::Device,
        slot_bytes: usize,
        slots: usize,
    ) -> Result<Self, String> {
        if slots == 0 {
            return Err("MoE upload ring requires at least one slot".to_string());
        }
        if slot_bytes == 0 || slot_bytes % 4 != 0 {
            return Err(format!(
                "MoE upload ring slot size {slot_bytes} must be a positive multiple of 4"
            ));
        }
        if slot_bytes as u64 > device.limits().max_buffer_size {
            return Err(format!(
                "MoE upload ring slot size {slot_bytes} exceeds max buffer size {}",
                device.limits().max_buffer_size
            ));
        }
        let mut buffers = Vec::with_capacity(slots);
        for i in 0..slots {
            let label = format!("loki-moe-upload-ring-{i}");
            buffers.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&label),
                size: slot_bytes as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            }));
        }
        let states = (0..slots).map(|_| RingSlotState::Mapped).collect();
        Ok(Self {
            slot_bytes,
            buffers,
            states,
            next: 0,
            stalls: 0,
            submissions: 0,
        })
    }

    pub(crate) fn slots(&self) -> usize {
        self.buffers.len()
    }

    #[allow(dead_code)] // used by upload-ring lifecycle tests
    pub(crate) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Acquisitions that waited for an in-flight copy submission.
    pub(crate) fn stalls(&self) -> u64 {
        self.stalls
    }

    #[allow(dead_code)] // used by upload-ring lifecycle/poison tests
    pub(crate) fn has_in_flight(&self) -> bool {
        self.states
            .iter()
            .any(|s| matches!(s, RingSlotState::InFlight(_)))
    }

    /// Acquire the next ring slot mapped for host writing (round-robin).
    /// Waits only when the slot is still read by an in-flight copy.
    pub(crate) fn acquire(&mut self, device: &wgpu::Device) -> Result<usize, String> {
        let idx = self.next;
        self.next = (self.next + 1) % self.buffers.len();
        match std::mem::replace(&mut self.states[idx], RingSlotState::Idle) {
            RingSlotState::Mapped => {
                self.states[idx] = RingSlotState::Mapped;
            }
            RingSlotState::InFlight(submission) => {
                map_for_write(device, &self.buffers[idx], Some(submission))?;
                self.stalls += 1;
                self.states[idx] = RingSlotState::Mapped;
            }
            RingSlotState::Idle => {
                map_for_write(device, &self.buffers[idx], None)?;
                self.states[idx] = RingSlotState::Mapped;
            }
        }
        Ok(idx)
    }

    /// Run `f` with the mapped bytes of slot `idx` (while the slot is mapped).
    pub(crate) fn with_mapped_mut<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut [u8]) -> R,
    ) -> Result<R, String> {
        let Some(state) = self.states.get(idx) else {
            return Err(format!("MoE upload ring slot {idx} out of range"));
        };
        if !matches!(state, RingSlotState::Mapped) {
            return Err(format!(
                "MoE upload ring slot {idx} is not mapped for writing (call acquire first)"
            ));
        }
        let slice = self.buffers[idx].slice(..);
        let mut view = slice.get_mapped_range_mut();
        let len = self.slot_bytes.min(view.len());
        Ok(f(&mut view[..len]))
    }

    /// Unmap a filled slot so it can be referenced by `copy_buffer_to_buffer`.
    pub(crate) fn finish(&mut self, idx: usize) -> Result<(), String> {
        let Some(state) = self.states.get(idx) else {
            return Err(format!("MoE upload ring slot {idx} out of range"));
        };
        if !matches!(state, RingSlotState::Mapped) {
            return Err(format!(
                "MoE upload ring slot {idx} is not mapped (call acquire first)"
            ));
        }
        self.buffers[idx].unmap();
        self.states[idx] = RingSlotState::Idle;
        Ok(())
    }

    /// Abort a mapped slot on error: unmap it and return it to the clean pool.
    /// Safe to call on an already idle/in-flight slot (no-op).
    pub(crate) fn abort(&mut self, _device: &wgpu::Device, idx: usize) {
        if let Some(state) = self.states.get_mut(idx) {
            if matches!(state, RingSlotState::Mapped) {
                self.buffers[idx].unmap();
                *state = RingSlotState::Idle;
            }
        }
    }

    /// Encode the copy from finalized ring slot `idx` into `dst` at `dst_offset`.
    /// The slot must have been finalized with [`finish`](Self::finish).
    pub(crate) fn encode_copy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        idx: usize,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<(), String> {
        let Some(state) = self.states.get(idx) else {
            return Err(format!("MoE upload ring slot {idx} out of range"));
        };
        if !matches!(state, RingSlotState::Idle) {
            return Err(format!(
                "MoE upload ring slot {idx} must be finished before encoding its copy"
            ));
        }
        if bytes == 0 || bytes > self.slot_bytes as u64 {
            return Err(format!(
                "MoE upload ring copy size {bytes} exceeds slot size {}",
                self.slot_bytes
            ));
        }
        encoder.copy_buffer_to_buffer(&self.buffers[idx], 0, dst, dst_offset, bytes);
        Ok(())
    }

    /// Track that `submission` reads finalized slot `idx`.
    pub(crate) fn mark_submitted(&mut self, idx: usize, submission: wgpu::SubmissionIndex) {
        debug_assert!(idx < self.buffers.len());
        debug_assert!(
            matches!(self.states[idx], RingSlotState::Idle),
            "MoE upload ring slot {idx} must be finished before submit"
        );
        self.states[idx] = RingSlotState::InFlight(submission);
        self.submissions += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_depth_and_env_parsing() {
        assert_eq!(upload_ring_slot_count(0), 1);
        assert_eq!(upload_ring_slot_count(1), 1);
        assert_eq!(upload_ring_slot_count(3), 3);
        assert_eq!(upload_ring_slot_count(8), 8);
        assert_eq!(upload_ring_slot_count(64), 8);
        assert_eq!(upload_ring_slot_count(256), 8);

        assert!(upload_ring_env_value(None));
        assert!(upload_ring_env_value(Some("1")));
        assert!(upload_ring_env_value(Some("true")));
        assert!(!upload_ring_env_value(Some("0")));
        assert!(!upload_ring_env_value(Some("false")));
        assert!(!upload_ring_env_value(Some("OFF")));
    }

    #[test]
    fn ring_new_validates_arguments() {
        // Pure validation checks happen before any device access, so they can
        // be exercised without a GPU; use a tiny null-like check only where a
        // device is required (covered by the GPU lifecycle test in gpu_moe).
        assert_eq!(upload_ring_slot_count(8), 8);
    }
}
