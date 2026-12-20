//! Persistent mapped upload ring for GPU MoE expert misses (Phase 2B-1).
//!
//! Each ring slot is a host-writable buffer (`MAP_WRITE | COPY_SRC`, created
//! mapped) holding one expert slot. On a cache miss the host packs/copies the
//! expert directly into a mapped ring slot, unmaps it, and the wave encodes a
//! copy-only command buffer (`copy_buffer_to_buffer` ring slot -> shard) that
//! is submitted **before** the wave's compute encoder. The ring tracks that
//! copy submission's [`wgpu::SubmissionIndex`] (not the later compute
//! submission), so a wrapped slot only waits for the prior upload copy while
//! compute can still be executing. Queue FIFO order preserves copy-before-
//! compute visibility.
//!
//! On ring wrap, [`MoeUploadRing::acquire`] remaps an in-flight slot after
//! polling/ waiting for its tracked copy submission; `inflight_reuses` counts
//! every reuse of an InFlight slot, `stall_ns` records time spent inside
//! `Maintain::wait_for`, and `stalls` counts only waits at/above
//! [`MOE_RING_STALL_THRESHOLD_NS`] (so already-complete submissions are not
//! misreported as stalls). Mechanics mirror `page_cache::StagingRing`; the ring
//! is sized separately and carries its own state machine/abort path.

use std::sync::mpsc;
use std::time::Instant;

/// Waits shorter than this (50 microseconds) are treated as polling overhead
/// rather than a stall; exact blocked time is still reported in
/// `upload_ring_stall_ns`.
pub(crate) const MOE_RING_STALL_THRESHOLD_NS: u64 = 50_000;

/// Whether a measured ring remap wait counts as a stall (`>= 50 us`).
#[inline]
pub(crate) fn is_ring_stall(wait_ns: u64) -> bool {
    wait_ns >= MOE_RING_STALL_THRESHOLD_NS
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

/// Read `LOKI_MOE_UPLOAD_RING` once per call (context creation).
pub(crate) fn upload_ring_env_enabled() -> bool {
    upload_ring_env_value(std::env::var("LOKI_MOE_UPLOAD_RING").ok().as_deref())
}

/// Whether the upload ring is disabled for this context. Tests route disable
/// through the process-wide atomic override (`TestUploadRingDisabled`) instead
/// of mutating `LOKI_MOE_UPLOAD_RING`, which could leak into parallel tests;
/// production reads the env var. The env string parser is pure-tested.
pub(crate) fn upload_ring_disabled() -> bool {
    #[cfg(test)]
    if crate::gpu::TEST_UPLOAD_RING_DISABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    !upload_ring_env_enabled()
}

/// Pure validation of ring geometry (device-independent, unit-testable).
pub(crate) fn validate_ring_args(
    slot_bytes: usize,
    slots: usize,
    max_buffer_size: u64,
) -> Result<(), String> {
    if slots == 0 {
        return Err("MoE upload ring requires at least one slot".to_string());
    }
    if slot_bytes == 0 || slot_bytes % 4 != 0 {
        return Err(format!(
            "MoE upload ring slot size {slot_bytes} must be a positive multiple of 4"
        ));
    }
    if slot_bytes as u64 > max_buffer_size {
        return Err(format!(
            "MoE upload ring slot size {slot_bytes} exceeds max buffer size {max_buffer_size}"
        ));
    }
    Ok(())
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
/// Returns nanoseconds spent in `Maintain::wait_for` for an in-flight slot.
fn map_for_write(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    wait: Option<wgpu::SubmissionIndex>,
) -> Result<u64, String> {
    let (tx, rx) = mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Write, move |res| {
            let _ = tx.send(res.map_err(|e| e.to_string()));
        });
    let wait_ns = match wait {
        Some(submission) => {
            // If the queue is already empty the tracked copy is complete; skip
            // the blocking wait entirely. Otherwise time the wait_for poll.
            if device.poll(wgpu::Maintain::Poll).is_queue_empty() {
                0
            } else {
                let t = Instant::now();
                let _ = device.poll(wgpu::Maintain::wait_for(submission));
                t.elapsed().as_nanos().min(u64::MAX as u128) as u64
            }
        }
        None => {
            let _ = device.poll(wgpu::Maintain::Wait);
            0
        }
    };
    let mut spins = 0u32;
    loop {
        match rx.try_recv() {
            Ok(res) => {
                return res
                    .map(|()| wait_ns)
                    .map_err(|e| format!("MoE upload ring map failed: {e}"))
            }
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
    inflight_reuses: u64,
    stall_ns: u64,
    submissions: u64,
}

impl MoeUploadRing {
    pub(crate) fn new(
        device: &wgpu::Device,
        slot_bytes: usize,
        slots: usize,
    ) -> Result<Self, String> {
        validate_ring_args(slot_bytes, slots, device.limits().max_buffer_size)?;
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
            inflight_reuses: 0,
            stall_ns: 0,
            submissions: 0,
        })
    }

    pub(crate) fn slots(&self) -> usize {
        self.buffers.len()
    }

    pub(crate) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// In-flight slot acquisitions that blocked >= threshold on the prior copy.
    pub(crate) fn stalls(&self) -> u64 {
        self.stalls
    }

    /// Every acquisition that reused an InFlight slot (before checking whether
    /// the prior copy submission had already completed).
    pub(crate) fn inflight_reuses(&self) -> u64 {
        self.inflight_reuses
    }

    /// Nanoseconds spent in `Maintain::wait_for` while remapping slots.
    pub(crate) fn stall_ns(&self) -> u64 {
        self.stall_ns
    }

    #[cfg(test)]
    pub(crate) fn has_in_flight(&self) -> bool {
        self.in_flight_count() > 0
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.states
            .iter()
            .filter(|s| matches!(s, RingSlotState::InFlight(_)))
            .count()
    }

    #[allow(dead_code)] // used by upload-ring tests
    pub(crate) fn mapped_count(&self) -> usize {
        self.states
            .iter()
            .filter(|s| matches!(s, RingSlotState::Mapped))
            .count()
    }

    /// Acquire the next ring slot mapped for host writing (round-robin).
    /// Waits only when the slot is still tracked by an in-flight copy.
    pub(crate) fn acquire(&mut self, device: &wgpu::Device) -> Result<usize, String> {
        let idx = self.next;
        self.next = (self.next + 1) % self.buffers.len();
        match std::mem::replace(&mut self.states[idx], RingSlotState::Idle) {
            RingSlotState::Mapped => {
                self.states[idx] = RingSlotState::Mapped;
            }
            RingSlotState::InFlight(submission) => {
                self.inflight_reuses += 1;
                let wait_ns = map_for_write(device, &self.buffers[idx], Some(submission))?;
                self.stall_ns = self.stall_ns.saturating_add(wait_ns);
                if is_ring_stall(wait_ns) {
                    self.stalls += 1;
                }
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

    /// Unmap every currently mapped slot (used when poisoning the cache after
    /// a worker panic left ring slots mapped). Tracked in-flight copies remain
    /// tracked and complete asynchronously; poisoned caches never reuse them.
    pub(crate) fn abort_all_mapped(&mut self) {
        for (i, state) in self.states.iter_mut().enumerate() {
            if matches!(state, RingSlotState::Mapped) {
                self.buffers[i].unmap();
                *state = RingSlotState::Idle;
            }
        }
    }

    /// Block until all GPU work completes and clear in-flight tracking (tests /
    /// shutdown diagnostics).
    #[cfg(test)]
    pub(crate) fn wait_all(&mut self, device: &wgpu::Device) {
        if self.has_in_flight() {
            let _ = device.poll(wgpu::Maintain::Wait);
            for state in &mut self.states {
                if matches!(state, RingSlotState::InFlight(_)) {
                    *state = RingSlotState::Idle;
                }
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

    /// Track that the copy `submission` reads finalized slot `idx`.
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
        assert_eq!(crate::moe_cache::upload_ring_slots_for(1), 1);
        assert_eq!(crate::moe_cache::upload_ring_slots_for(3), 3);
        assert_eq!(crate::moe_cache::upload_ring_slots_for(8), 8);
        assert_eq!(crate::moe_cache::upload_ring_slots_for(64), 8);
        assert_eq!(crate::moe_cache::upload_ring_slots_for(256), 8);

        assert!(upload_ring_env_value(None));
        assert!(upload_ring_env_value(Some("1")));
        assert!(upload_ring_env_value(Some("true")));
        assert!(!upload_ring_env_value(Some("0")));
        assert!(!upload_ring_env_value(Some("false")));
        assert!(!upload_ring_env_value(Some("OFF")));
    }

    #[test]
    fn ring_validate_arguments_pure() {
        assert!(validate_ring_args(64, 1, 1024).is_ok());
        assert!(validate_ring_args(64, 8, 1024).is_ok());
        // Error cases are pure (no device required).
        let err = validate_ring_args(64, 0, 1024).unwrap_err();
        assert!(err.contains("at least one slot"), "{err}");
        let err = validate_ring_args(0, 2, 1024).unwrap_err();
        assert!(err.contains("positive multiple of 4"), "{err}");
        let err = validate_ring_args(65, 2, 1024).unwrap_err();
        assert!(err.contains("positive multiple of 4"), "{err}");
        let err = validate_ring_args(2048, 2, 1024).unwrap_err();
        assert!(err.contains("exceeds max buffer size"), "{err}");
    }

    #[test]
    fn ring_stall_threshold_boundaries() {
        assert_eq!(MOE_RING_STALL_THRESHOLD_NS, 50_000);
        assert!(!is_ring_stall(0));
        assert!(!is_ring_stall(49_999));
        assert!(is_ring_stall(50_000));
        assert!(is_ring_stall(50_001));
    }
}
