//! GPU-side page cache primitives: page pool, persistently-mapped staging ring, synthetic
//! page-table consumer kernel, and overlapped upload → compute pipelines.
//!
//! This is the GPU half of a paged KV / expert cache on Windows/wgpu. MFlashKV (C++/CUDA/Linux)
//! lets the GPU consume staging pages and issue batched descriptor I/O directly; on Windows/wgpu
//! there is no GPU-initiated NVMe doorbell, so host threads (eventually `loki-io`'s aligned 4 KiB
//! block I/O) produce pages in host memory, stage them through [`StagingRing`], and copy them
//! with `copy_buffer_to_buffer` into a [`GpuPagePool`] of fixed-size physical page slots. A
//! page-table consumer kernel ([`PageTransform`], standing in for paged attention / expert
//! gathers) then reads pages through logical→physical slot mappings.
//!
//! # Components
//!
//! * [`StagingRing`] — `K` host-writable staging buffers (`MAP_WRITE | COPY_SRC`, created mapped)
//!   with per-slot completion tracking. wgpu 0.20 requires every buffer referenced by a
//!   submitted command buffer to be unmapped, so a slot's lifecycle is: mapped (host writes) →
//!   `unmap()` → `copy_buffer_to_buffer` submitted (slot tracks its [`wgpu::SubmissionIndex`]) →
//!   on ring wrap [`StagingRing::acquire`] remaps the slot once that copy submission completes
//!   (`Maintain::WaitForSubmissionIndex`), so host fills overlap with earlier GPU copies until
//!   the ring wraps. wgpu 0.20 command buffers are consumed on submit, so the ring submits one
//!   tiny encoder per batch of copies.
//! * [`GpuPagePool`] — `N` physical page slots in one GPU storage buffer (`STORAGE | COPY_DST |
//!   COPY_SRC`), backed by a [`StagingRing`] for uploads and a mapped readback buffer for
//!   downloads. `upload_page` / `upload_pages_batch` (multiple pages in one command encoder, or
//!   chunked across the ring when the batch exceeds its depth) / `download_page`.
//! * [`PageTransform`] — synthetic page-table consumer (`shaders/page_transform.wgsl`): gathers
//!   logical pages through a page table and applies `rounds` of integer mixing per word. It is
//!   the tunable "GPU compute" side of the overlap benchmark.
//! * [`PagePipeline`] — processes `P` logical pages through fetch (host) → upload (staging ring
//!   → pool slots) → compute into an output buffer, in three modes: [`PagePipeline::serial`]
//!   (wait for readback every chunk), [`PagePipeline::overlapped`] (async submits, host fetches
//!   chunk `c+1` while the GPU copies/computes chunk `c`, single readback at the end), and
//!   [`PagePipeline::overlapped_prefetch`] (same, with a scoped background thread that runs the
//!   [`PageFetcher`] ahead of the GPU by a bounded number of pages).
//! * [`PageFetcher`] / [`MemoryPageFetcher`] — host-side page producer trait. A memory-backed
//!   synthetic fetcher is provided here; the `loki-io` integration wraps its two-stage aligned
//!   block I/O in the same trait (see `docs/MFLASHKV_WINDOWS.md`).
//!
//! # Staging lifetime (wgpu 0.20 specifics)
//!
//! A tempting design is to keep staging buffers mapped for their whole lifetime and submit copies
//! that read them directly. wgpu 0.20 rejects that submission with `Validation Error: Buffer ...
//! is still mapped`. Instead each [`StagingRing`] slot is mapped only while the host fills it,
//! unmapped before the copy is submitted, and remapped by [`StagingRing::acquire`] after its
//! previous copy submission has completed. The host-visible mapping is never held while the GPU
//! reads the buffer, so no cross-backend coherence assumption is needed.

use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gpu_headless::read_mapped_buffer;

/// Default page size: 4 KiB, matching one `loki-io` block.
pub const DEFAULT_PAGE_BYTES: usize = 4096;
/// Default number of staging buffers in a ring.
pub const DEFAULT_STAGING_SLOTS: usize = 4;
/// Upper bound on a single page size (16 MiB).
pub const MAX_PAGE_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on logical pages per [`PageTransform`] / [`PagePipeline`] run.
pub const MAX_PAGES: u32 = 1 << 20;

const TRANSFORM_WORKGROUP: u32 = 256;
const TRANSFORM_SHADER: &str = include_str!("shaders/page_transform.wgsl");

const _: () = assert!(DEFAULT_PAGE_BYTES % 4 == 0);
const _: () = assert!(MAX_PAGE_BYTES % 4 == 0);

/// Errors returned by the page cache primitives.
#[derive(Debug, Error)]
pub enum PageCacheError {
    #[error("page_bytes must be a nonzero multiple of 4 (got {0})")]
    InvalidPageBytes(usize),
    #[error("page_bytes {0} exceeds the supported maximum of {MAX_PAGE_BYTES} bytes")]
    PageTooLarge(usize),
    #[error("number of page slots must be at least 1")]
    NoPageSlots,
    #[error("number of staging slots must be at least 1")]
    NoStagingSlots,
    #[error("page slot {slot} is out of range (pool holds {slots} slots)")]
    SlotOutOfRange { slot: u32, slots: u32 },
    #[error("page slice length {len} does not match page_bytes {page_bytes}")]
    BadPageLength { len: usize, page_bytes: usize },
    #[error("pool of {slots} x {page_bytes} bytes exceeds the device storage binding limit {limit} bytes")]
    PoolTooLarge {
        slots: u32,
        page_bytes: usize,
        limit: u64,
    },
    #[error("pages buffer of {size} bytes exceeds the device storage binding limit {limit} bytes")]
    PagesBufferTooLarge { size: u64, limit: u64 },
    #[error("output capacity of {max_pages} x {page_bytes} bytes exceeds the device storage binding limit {limit} bytes")]
    OutputTooLarge {
        max_pages: u32,
        page_bytes: usize,
        limit: u64,
    },
    #[error("device limits are insufficient for the page kernel: {0}")]
    UnsupportedDevice(String),
    #[error("invalid pipeline config: {0}")]
    InvalidConfig(String),
    #[error("too many pages in one call: {pages} exceeds page-table capacity {max_pages}")]
    TooManyPages { pages: u32, max_pages: u32 },
    #[error("GPU readback failed: {0}")]
    Readback(String),
    #[error("GPU staging buffer mapping failed: {0}")]
    Map(String),
    #[error("page fetch failed for page {page}: {reason}")]
    Fetch { page: u32, reason: String },
}

fn validate_page_bytes(page_bytes: usize) -> Result<(), PageCacheError> {
    if page_bytes == 0 || page_bytes % 4 != 0 {
        return Err(PageCacheError::InvalidPageBytes(page_bytes));
    }
    if page_bytes > MAX_PAGE_BYTES {
        return Err(PageCacheError::PageTooLarge(page_bytes));
    }
    Ok(())
}

pub(crate) fn map_read(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<u8>, PageCacheError> {
    read_mapped_buffer(device, buffer, len).map_err(PageCacheError::Readback)
}

// ---------------------------------------------------------------------------------------------
// StagingRing
// ---------------------------------------------------------------------------------------------

/// Per-slot lifecycle of a staging buffer.
enum SlotState {
    /// Mapped for host writes; [`StagingRing::write_slot`] fills it and unmaps it again.
    Mapped,
    /// Unmapped and not referenced by any in-flight submission; must be mapped before reuse.
    Idle,
    /// Unmapped and read by the tracked copy submission; must wait for it before remapping.
    InFlight(wgpu::SubmissionIndex),
}

/// Map `buffer` for host writing, blocking until `wait` (the last submission that read it, if
/// any) has completed and the mapping callback has fired.
fn map_for_write(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    wait: Option<wgpu::SubmissionIndex>,
) -> Result<(), PageCacheError> {
    let (tx, rx) = std::sync::mpsc::channel();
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
    // Completing the submission that last used the buffer resolves the pending mapping and fires
    // the callback during poll; poll briefly more in case a backend defers the callback.
    let mut spins = 0u32;
    loop {
        match rx.try_recv() {
            Ok(res) => return res.map_err(PageCacheError::Map),
            Err(std::sync::mpsc::TryRecvError::Empty) if spins < 4096 => {
                let _ = device.poll(wgpu::Maintain::Poll);
                std::thread::yield_now();
                spins += 1;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                return Err(PageCacheError::Map(
                    "mapping callback did not fire after polling".to_string(),
                ));
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                return Err(PageCacheError::Map(
                    "mapping callback channel disconnected".to_string(),
                ));
            }
        }
    }
}

/// Ring of host-writable staging buffers with per-slot completion tracking.
///
/// Each buffer is `page_bytes` bytes, created with `MAP_WRITE | COPY_SRC` and mapped at creation.
/// A slot is mapped only while the host fills it: [`acquire`](Self::acquire) returns a mapped
/// slot (waiting for its previous copy submission when the ring wraps), [`write_slot`](Self::write_slot)
/// copies the page in and unmaps the buffer so it can be submitted, and [`mark_submitted`](Self::mark_submitted)
/// records the copy's [`wgpu::SubmissionIndex`] so the next reuse of that slot waits for it.
/// `stalls` counts how many slot acquisitions had to wait for a previous copy submission.
pub struct StagingRing {
    page_bytes: usize,
    buffers: Vec<wgpu::Buffer>,
    states: Vec<SlotState>,
    next: usize,
    submissions: u64,
    stalls: u64,
}

impl StagingRing {
    /// Create a ring of `slots` mapped staging buffers, each `page_bytes` bytes long
    /// (`page_bytes` must be a nonzero multiple of 4).
    pub fn new(
        device: &wgpu::Device,
        page_bytes: usize,
        slots: usize,
    ) -> Result<Self, PageCacheError> {
        validate_page_bytes(page_bytes)?;
        if slots == 0 {
            return Err(PageCacheError::NoStagingSlots);
        }
        let mut buffers = Vec::with_capacity(slots);
        for i in 0..slots {
            let label = format!("loki-staging-{i}");
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&label),
                size: page_bytes as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            buffers.push(buffer);
        }
        let states = (0..slots).map(|_| SlotState::Mapped).collect();
        Ok(Self {
            page_bytes,
            buffers,
            states,
            next: 0,
            submissions: 0,
            stalls: 0,
        })
    }

    /// Number of staging buffers in the ring.
    pub fn slots(&self) -> usize {
        self.buffers.len()
    }

    /// Byte capacity of each staging buffer.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Number of copy submissions recorded with [`mark_submitted`](Self::mark_submitted).
    pub fn submissions(&self) -> u64 {
        self.submissions
    }

    /// Number of times [`acquire`](Self::acquire) had to wait for a previous copy submission that
    /// still read the slot it handed out.
    pub fn stalls(&self) -> u64 {
        self.stalls
    }

    /// Whether any staging slot still tracks an in-flight copy submission.
    pub fn has_in_flight(&self) -> bool {
        self.states
            .iter()
            .any(|state| matches!(state, SlotState::InFlight(_)))
    }

    /// The raw staging buffer at ring position `idx` (for custom copy encoding).
    pub fn staging_buffer(&self, idx: usize) -> &wgpu::Buffer {
        &self.buffers[idx]
    }

    /// Acquire the next ring slot (round-robin) mapped and ready for host writing.
    ///
    /// If the slot still tracks an in-flight copy submission, this first maps the buffer for
    /// writing and blocks with `Maintain::WaitForSubmissionIndex` until that copy has completed
    /// (counted in [`stalls`](Self::stalls)). Unsubmitted slots are simply mapped.
    pub fn acquire(&mut self, device: &wgpu::Device) -> Result<usize, PageCacheError> {
        let idx = self.next;
        self.next = (self.next + 1) % self.buffers.len();
        match std::mem::replace(&mut self.states[idx], SlotState::Idle) {
            SlotState::Mapped => {
                self.states[idx] = SlotState::Mapped;
            }
            SlotState::InFlight(submission) => {
                map_for_write(device, &self.buffers[idx], Some(submission))?;
                self.stalls += 1;
                self.states[idx] = SlotState::Mapped;
            }
            SlotState::Idle => {
                // Not referenced by any tracked submission; map with a plain device wait.
                map_for_write(device, &self.buffers[idx], None)?;
                self.states[idx] = SlotState::Mapped;
            }
        }
        Ok(idx)
    }

    /// Copy `host_src` (exactly `page_bytes` bytes) into the mapped memory of staging slot `idx`
    /// and unmap the buffer so it can be referenced by a copy command.
    pub fn write_slot(&mut self, idx: usize, host_src: &[u8]) -> Result<(), PageCacheError> {
        if host_src.len() != self.page_bytes {
            return Err(PageCacheError::BadPageLength {
                len: host_src.len(),
                page_bytes: self.page_bytes,
            });
        }
        if !matches!(self.states[idx], SlotState::Mapped) {
            return Err(PageCacheError::Map(format!(
                "staging slot {idx} is not mapped for writing (call acquire first)"
            )));
        }
        {
            let slice = self.buffers[idx].slice(..);
            let mut view = slice.get_mapped_range_mut();
            view.copy_from_slice(host_src);
        }
        self.buffers[idx].unmap();
        self.states[idx] = SlotState::Idle;
        Ok(())
    }

    /// Record that the slots in `indices` were read by the copy submission `submission`.
    ///
    /// Every listed slot must have been filled with [`write_slot`](Self::write_slot) (and thus
    /// unmapped) and submitted in that submission.
    pub fn mark_submitted(&mut self, indices: &[usize], submission: wgpu::SubmissionIndex) {
        for &idx in indices {
            debug_assert!(idx < self.buffers.len());
            debug_assert!(
                matches!(self.states[idx], SlotState::Idle),
                "staging slot {idx} must be unmapped via write_slot before submit"
            );
            self.states[idx] = SlotState::InFlight(submission.clone());
        }
        self.submissions += 1;
    }

    /// Block until all submitted GPU work has completed and clear in-flight tracking.
    ///
    /// Slots whose copies were in flight become idle; they are remapped on their next
    /// [`acquire`](Self::acquire).
    pub fn wait_all(&mut self, device: &wgpu::Device) {
        if self.has_in_flight() {
            let _ = device.poll(wgpu::Maintain::Wait);
            for state in &mut self.states {
                if matches!(state, SlotState::InFlight(_)) {
                    *state = SlotState::Idle;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GpuPagePool
// ---------------------------------------------------------------------------------------------

/// GPU pool of fixed-size page slots backed by a mapped [`StagingRing`] for uploads.
///
/// Physical page slots live in one storage buffer (`num_slots * page_bytes` bytes). Uploads copy
/// staging → slot with `copy_buffer_to_buffer`; downloads copy slot → a reusable mapped readback
/// buffer and wait for it. Submissions are ordered on the queue, so a compute kernel submitted
/// after an upload observes the uploaded page, and `download_page` always observes all previously
/// submitted uploads.
pub struct GpuPagePool {
    page_bytes: usize,
    num_slots: u32,
    pages: wgpu::Buffer,
    ring: StagingRing,
    readback: wgpu::Buffer,
}

impl GpuPagePool {
    /// Create a pool of `num_slots` pages of `page_bytes` bytes each, with a staging ring of
    /// `staging_slots` mapped buffers.
    pub fn new(
        device: &wgpu::Device,
        num_slots: u32,
        page_bytes: usize,
        staging_slots: usize,
    ) -> Result<Self, PageCacheError> {
        validate_page_bytes(page_bytes)?;
        if num_slots == 0 {
            return Err(PageCacheError::NoPageSlots);
        }
        let total = page_bytes as u64 * num_slots as u64;
        let limit = device.limits().max_storage_buffer_binding_size as u64;
        if total > limit {
            return Err(PageCacheError::PoolTooLarge {
                slots: num_slots,
                page_bytes,
                limit,
            });
        }
        let pages = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-page-pool"),
            size: total,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ring = StagingRing::new(device, page_bytes, staging_slots)?;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-page-readback"),
            size: page_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            page_bytes,
            num_slots,
            pages,
            ring,
            readback,
        })
    }

    /// Create a pool with [`DEFAULT_PAGE_BYTES`] (4 KiB) pages and [`DEFAULT_STAGING_SLOTS`]
    /// staging buffers.
    pub fn new_default(device: &wgpu::Device, num_slots: u32) -> Result<Self, PageCacheError> {
        Self::new(device, num_slots, DEFAULT_PAGE_BYTES, DEFAULT_STAGING_SLOTS)
    }

    /// Page size in bytes.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Number of physical page slots.
    pub fn num_slots(&self) -> u32 {
        self.num_slots
    }

    /// Byte offset of physical slot `slot` inside [`pages_buffer`](Self::pages_buffer).
    pub fn slot_offset(&self, slot: u32) -> u64 {
        slot as u64 * self.page_bytes as u64
    }

    /// The GPU storage buffer holding all physical page slots (`num_slots * page_bytes` bytes).
    pub fn pages_buffer(&self) -> &wgpu::Buffer {
        &self.pages
    }

    /// The upload staging ring.
    pub fn ring(&self) -> &StagingRing {
        &self.ring
    }

    /// Mutable access to the upload staging ring.
    pub fn ring_mut(&mut self) -> &mut StagingRing {
        &mut self.ring
    }

    fn check_slot(&self, slot: u32) -> Result<(), PageCacheError> {
        if slot >= self.num_slots {
            return Err(PageCacheError::SlotOutOfRange {
                slot,
                slots: self.num_slots,
            });
        }
        Ok(())
    }

    /// Upload one page (`host_slice.len() == page_bytes`) into physical slot `slot`.
    ///
    /// Writes into the next staging ring slot (waiting only if that staging slot is still being
    /// read by an older copy), then submits one `copy_buffer_to_buffer`. The copy is ordered on
    /// the queue with all previously submitted work; this call does not wait for completion.
    pub fn upload_page(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        host_slice: &[u8],
    ) -> Result<(), PageCacheError> {
        self.upload_pages_batch(device, queue, &[(slot, host_slice)])
    }

    /// Upload several pages, preserving the order of `uploads`.
    ///
    /// All slots and lengths are validated before any staging buffer is touched. When
    /// `uploads.len()` exceeds the staging ring depth, the batch is split into chunks; each chunk
    /// is written to distinct staging slots, encoded as one command buffer with one
    /// `copy_buffer_to_buffer` per page, submitted once, and recorded as in flight on those
    /// staging slots.
    pub fn upload_pages_batch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploads: &[(u32, &[u8])],
    ) -> Result<(), PageCacheError> {
        for &(slot, data) in uploads {
            self.check_slot(slot)?;
            if data.len() != self.page_bytes {
                return Err(PageCacheError::BadPageLength {
                    len: data.len(),
                    page_bytes: self.page_bytes,
                });
            }
        }
        if uploads.is_empty() {
            return Ok(());
        }
        let depth = self.ring.slots();
        for chunk in uploads.chunks(depth) {
            let mut acquired: Vec<(usize, u32)> = Vec::with_capacity(chunk.len());
            for &(slot, data) in chunk {
                let idx = self.ring.acquire(device)?;
                self.ring.write_slot(idx, data)?;
                acquired.push((idx, slot));
            }
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("loki-page-upload"),
            });
            for &(idx, slot) in &acquired {
                encoder.copy_buffer_to_buffer(
                    self.ring.staging_buffer(idx),
                    0,
                    &self.pages,
                    self.slot_offset(slot),
                    self.page_bytes as u64,
                );
            }
            let submission = queue.submit(Some(encoder.finish()));
            let indices: Vec<usize> = acquired.iter().map(|&(idx, _)| idx).collect();
            self.ring.mark_submitted(&indices, submission);
        }
        Ok(())
    }

    /// Download the contents of physical slot `slot` to host memory, waiting for completion.
    ///
    /// Copies the slot into the pool's reusable readback buffer, submits, maps, and polls
    /// `Maintain::Wait`; all earlier GPU work (including uploads and compute) is complete when
    /// this returns.
    pub fn download_page(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
    ) -> Result<Vec<u8>, PageCacheError> {
        self.check_slot(slot)?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-page-download"),
        });
        encoder.copy_buffer_to_buffer(
            &self.pages,
            self.slot_offset(slot),
            &self.readback,
            0,
            self.page_bytes as u64,
        );
        queue.submit(Some(encoder.finish()));
        map_read(device, &self.readback, self.page_bytes)
    }

    /// Wait until all submitted GPU work has completed and clear staging in-flight tracking.
    pub fn wait_idle(&mut self, device: &wgpu::Device) {
        self.ring.wait_all(device);
    }
}

// ---------------------------------------------------------------------------------------------
// PageTransform (synthetic page-table consumer)
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TransformParams {
    page_base: u32,
    num_pages: u32,
    words_per_page: u32,
    rounds: u32,
}

/// One round of the synthetic word-mixing transform applied by `page_transform.wgsl`.
///
/// `v = v * 1664525 + 1013904223; v = rotl(v, 13)` with wrapping `u32` arithmetic.
pub fn mix_word(mut value: u32, rounds: u32) -> u32 {
    for _ in 0..rounds {
        value = value.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        value = value.rotate_left(13);
    }
    value
}

/// CPU reference for the page transform: interpret `page` as little-endian `u32` words and apply
/// [`mix_word`] with `rounds` to each.
pub fn expected_transform_words(page: &[u8], rounds: u32) -> Vec<u32> {
    page.chunks_exact(4)
        .map(|w| mix_word(u32::from_le_bytes([w[0], w[1], w[2], w[3]]), rounds))
        .collect()
}

/// One deterministic synthetic page word (`word_index`-th word of `page_key`).
pub fn synthetic_word(page_key: u32, word_index: u32, extra_rounds: u32) -> u32 {
    let v = page_key.wrapping_mul(0x9E37_79B1) ^ word_index.wrapping_mul(0x85EB_CA6B) ^ 0x27D4_EB2F;
    mix_word(v, extra_rounds)
}

/// Fill `dst` (little-endian `u32` words; a trailing partial word is left untouched) with the
/// deterministic pattern for `page_key`, applying `extra_rounds` extra mixing rounds per word.
pub fn fill_synthetic_page(page_key: u32, dst: &mut [u8], extra_rounds: u32) {
    for (i, chunk) in dst.chunks_exact_mut(4).enumerate() {
        let word = synthetic_word(page_key, i as u32, extra_rounds);
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

fn transform_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Synthetic page-table consumer over a [`GpuPagePool`]'s page buffer.
///
/// For each logical page `p` in `page_base..page_base + num_pages`, reads physical slot
/// `page_table[p]` from the persistent page-table buffer, transforms every word of
/// `pages[slot]` with `rounds` mixing rounds, and writes the result to `out[p]`. The page table
/// is written with `queue.write_buffer`; compute dispatches are one submission each and are
/// queued in order with pool uploads, so a compute dispatch always observes the uploads
/// submitted before it.
pub struct PageTransform {
    max_pages: u32,
    words_per_page: u32,
    page_bytes: usize,
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    page_table: wgpu::Buffer,
    out: wgpu::Buffer,
    out_staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl PageTransform {
    /// Create a consumer for `pages` (a `GpuPagePool::pages_buffer`) supporting page tables of
    /// up to `max_pages` logical pages with `page_bytes`-byte pages.
    pub fn new(
        device: &wgpu::Device,
        pages: &wgpu::Buffer,
        max_pages: u32,
        page_bytes: usize,
    ) -> Result<Self, PageCacheError> {
        validate_page_bytes(page_bytes)?;
        if max_pages == 0 || max_pages > MAX_PAGES {
            return Err(PageCacheError::InvalidConfig(format!(
                "max_pages must be in 1..={MAX_PAGES} (got {max_pages})"
            )));
        }
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < TRANSFORM_WORKGROUP
            || limits.max_compute_workgroup_size_x < TRANSFORM_WORKGROUP
        {
            return Err(PageCacheError::UnsupportedDevice(format!(
                "workgroup size {TRANSFORM_WORKGROUP} exceeds device limits"
            )));
        }
        if limits.max_storage_buffers_per_shader_stage < 3 {
            return Err(PageCacheError::UnsupportedDevice(format!(
                "kernel needs 3 storage buffers per stage, device allows {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let limit = limits.max_storage_buffer_binding_size as u64;
        if pages.size() > limit {
            return Err(PageCacheError::PagesBufferTooLarge {
                size: pages.size(),
                limit,
            });
        }
        let out_bytes = max_pages as u64 * page_bytes as u64;
        if out_bytes > limit {
            return Err(PageCacheError::OutputTooLarge {
                max_pages,
                page_bytes,
                limit,
            });
        }
        if max_pages as u64 * 4 > limit {
            return Err(PageCacheError::OutputTooLarge {
                max_pages,
                page_bytes: 4,
                limit,
            });
        }
        let words_per_page = (page_bytes / 4) as u32;

        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("loki-page-transform-params"),
            contents: bytemuck::bytes_of(&TransformParams {
                page_base: 0,
                num_pages: 0,
                words_per_page,
                rounds: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let page_table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-page-table"),
            size: max_pages as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-page-transform-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-page-transform-out-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("loki-page-transform-shader"),
            source: wgpu::ShaderSource::Wgsl(TRANSFORM_SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("loki-page-transform-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
                transform_entry(1, true),
                transform_entry(2, true),
                transform_entry(3, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("loki-page-transform-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("loki-page-transform-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "transform",
            compilation_options: Default::default(),
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("loki-page-transform-bind-group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pages.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: page_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            max_pages,
            words_per_page,
            page_bytes,
            pipeline,
            params,
            page_table,
            out,
            out_staging,
            bind_group,
        })
    }

    /// Maximum logical pages addressable by the page table / output buffer.
    pub fn max_pages(&self) -> u32 {
        self.max_pages
    }

    /// Page size in bytes.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// The GPU output buffer (`max_pages * page_bytes` bytes of `u32` words).
    pub fn out_buffer(&self) -> &wgpu::Buffer {
        &self.out
    }

    /// Replace the logical→physical page table (`table.len() <= max_pages`).
    pub fn set_page_table(&self, queue: &wgpu::Queue, table: &[u32]) -> Result<(), PageCacheError> {
        if table.len() > self.max_pages as usize {
            return Err(PageCacheError::TooManyPages {
                pages: table.len() as u32,
                max_pages: self.max_pages,
            });
        }
        if !table.is_empty() {
            queue.write_buffer(&self.page_table, 0, bytemuck::cast_slice(table));
        }
        Ok(())
    }

    /// Submit the transform for logical pages `page_base..page_base + num_pages` using the
    /// current page table. Does not wait; results land in `out[page_base..]` in queue order.
    pub fn submit_range(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        page_base: u32,
        num_pages: u32,
        rounds: u32,
    ) -> Result<(), PageCacheError> {
        if num_pages == 0 {
            return Ok(());
        }
        let end = page_base as u64 + num_pages as u64;
        if end > self.max_pages as u64 {
            return Err(PageCacheError::TooManyPages {
                pages: end.min(u32::MAX as u64) as u32,
                max_pages: self.max_pages,
            });
        }
        let words = num_pages as u64 * self.words_per_page as u64;
        if words > u32::MAX as u64 {
            return Err(PageCacheError::InvalidConfig(format!(
                "dispatch covers {words} words, exceeding u32 indexing"
            )));
        }
        let params = TransformParams {
            page_base,
            num_pages,
            words_per_page: self.words_per_page,
            rounds,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let groups = (words as u32).div_ceil(TRANSFORM_WORKGROUP);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-page-transform-submit"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("loki-page-transform"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Copy `out[page_base..page_base + num_pages]` back to the host, wait for completion, and
    /// return `num_pages * (page_bytes / 4)` transformed `u32` words.
    pub fn read_range(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        page_base: u32,
        num_pages: u32,
    ) -> Result<Vec<u32>, PageCacheError> {
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        let end = page_base as u64 + num_pages as u64;
        if end > self.max_pages as u64 {
            return Err(PageCacheError::TooManyPages {
                pages: end.min(u32::MAX as u64) as u32,
                max_pages: self.max_pages,
            });
        }
        let bytes = num_pages as u64 * self.page_bytes as u64;
        let src_offset = page_base as u64 * self.page_bytes as u64;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loki-page-transform-read"),
        });
        encoder.copy_buffer_to_buffer(&self.out, src_offset, &self.out_staging, 0, bytes);
        queue.submit(Some(encoder.finish()));
        let data = map_read(device, &self.out_staging, bytes as usize)?;
        Ok(bytemuck::cast_slice(&data).to_vec())
    }

    /// Synchronous convenience: set `table`, submit the transform for all pages, read back and
    /// return the transformed words.
    pub fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        table: &[u32],
        rounds: u32,
    ) -> Result<Vec<u32>, PageCacheError> {
        self.set_page_table(queue, table)?;
        self.submit_range(device, queue, 0, table.len() as u32, rounds)?;
        self.read_range(device, queue, 0, table.len() as u32)
    }
}

// ---------------------------------------------------------------------------------------------
// PageFetcher + overlapped pipeline
// ---------------------------------------------------------------------------------------------

/// Host-side page producer: fills `dst` (exactly the configured `page_bytes`) with the contents
/// of logical page `page_key`.
///
/// The trait is `Send` because [`PagePipeline::overlapped_prefetch`] runs it on a prefetch
/// worker thread. A `loki-io`-backed implementation will wait on its two-stage aligned block I/O
/// wave and copy completed 4 KiB blocks into `dst`; [`MemoryPageFetcher`] fills pages
/// synthetically.
pub trait PageFetcher: Send {
    /// Fill `dst` with page `page_key`'s bytes, or return a human-readable error.
    fn fetch(&mut self, page_key: u32, dst: &mut [u8]) -> Result<(), String>;
}

/// Memory-backed synthetic fetcher: fills each page with [`fill_synthetic_page`] and applies
/// `extra_rounds` of mixing per word to emulate host-side I/O latency when benchmarking overlap.
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryPageFetcher {
    /// Extra mixing rounds per page word (0 = just the deterministic pattern fill).
    pub extra_rounds: u32,
}

impl MemoryPageFetcher {
    /// Create a synthetic fetcher with `extra_rounds` mixing rounds per word.
    pub fn new(extra_rounds: u32) -> Self {
        Self { extra_rounds }
    }
}

impl PageFetcher for MemoryPageFetcher {
    fn fetch(&mut self, page_key: u32, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() % 4 != 0 {
            return Err(format!(
                "destination length {} is not a multiple of 4",
                dst.len()
            ));
        }
        fill_synthetic_page(page_key, dst, self.extra_rounds);
        Ok(())
    }
}

/// Configuration for [`PagePipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineConfig {
    /// Page size in bytes (nonzero multiple of 4; default 4096).
    pub page_bytes: usize,
    /// Physical page slots in the pool (`>= chunk_pages`).
    pub pool_slots: u32,
    /// Depth of the mapped staging ring (number of staging buffers).
    pub staging_slots: usize,
    /// Maximum logical pages per run (page table / output capacity).
    pub max_pages: u32,
    /// Pages per upload batch and per compute dispatch (`1..=pool_slots`, `<= max_pages`).
    pub chunk_pages: u32,
    /// Synthetic compute rounds per word for [`PageTransform`].
    pub compute_rounds: u32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            page_bytes: DEFAULT_PAGE_BYTES,
            pool_slots: 64,
            staging_slots: DEFAULT_STAGING_SLOTS,
            max_pages: 1024,
            chunk_pages: 8,
            compute_rounds: 16,
        }
    }
}

/// Result of one [`PagePipeline`] run.
#[derive(Debug, Clone)]
pub struct PipelineOutcome {
    /// Transformed words for every logical page, in fetch order
    /// (`pages * page_bytes / 4` little-endian `u32` words).
    pub outputs: Vec<u32>,
    /// Wall-clock time from the start of fetching the first page to the final host readback.
    pub elapsed: Duration,
    /// Staging ring slot-reuse waits that occurred during this run.
    pub ring_waits: u64,
    /// Staging copy submissions issued during this run.
    pub submissions: u64,
}

/// End-to-end paged pipeline: host fetch → staging ring → GPU page pool → page-table compute.
///
/// A `PagePipeline` owns a [`GpuPagePool`] and a [`PageTransform`] bound to the pool's page
/// buffer. Logical page `i` is uploaded to physical slot `i % pool_slots` and the page table maps
/// `table[i] = i % pool_slots`. Because `chunk_pages <= pool_slots`, pages within a chunk never
/// alias; slots reused by a later chunk are only overwritten after the earlier chunk's compute
/// has been submitted, and queue order makes that compute observe the old contents.
pub struct PagePipeline {
    config: PipelineConfig,
    pool: GpuPagePool,
    transform: PageTransform,
    chunk_buf: Vec<u8>,
    table: Vec<u32>,
}

impl PagePipeline {
    /// Create the pool, staging ring, page table, and compute pipelines for `config`.
    pub fn new(device: &wgpu::Device, config: PipelineConfig) -> Result<Self, PageCacheError> {
        validate_page_bytes(config.page_bytes)?;
        if config.pool_slots == 0 {
            return Err(PageCacheError::NoPageSlots);
        }
        if config.staging_slots == 0 {
            return Err(PageCacheError::NoStagingSlots);
        }
        if config.max_pages == 0 || config.max_pages > MAX_PAGES {
            return Err(PageCacheError::InvalidConfig(format!(
                "max_pages must be in 1..={MAX_PAGES} (got {})",
                config.max_pages
            )));
        }
        if config.chunk_pages == 0 {
            return Err(PageCacheError::InvalidConfig(
                "chunk_pages must be at least 1".to_string(),
            ));
        }
        if config.chunk_pages > config.pool_slots {
            return Err(PageCacheError::InvalidConfig(format!(
                "chunk_pages ({}) must not exceed pool_slots ({}) so pages in one chunk never alias physical slots",
                config.chunk_pages, config.pool_slots
            )));
        }
        if config.chunk_pages > config.max_pages {
            return Err(PageCacheError::InvalidConfig(format!(
                "chunk_pages ({}) must not exceed max_pages ({})",
                config.chunk_pages, config.max_pages
            )));
        }
        let chunk_bytes = (config.chunk_pages as usize)
            .checked_mul(config.page_bytes)
            .ok_or_else(|| PageCacheError::InvalidConfig("chunk buffer size overflow".into()))?;
        let pool = GpuPagePool::new(
            device,
            config.pool_slots,
            config.page_bytes,
            config.staging_slots,
        )?;
        let transform = PageTransform::new(
            device,
            pool.pages_buffer(),
            config.max_pages,
            config.page_bytes,
        )?;
        Ok(Self {
            config,
            pool,
            transform,
            chunk_buf: vec![0u8; chunk_bytes],
            table: Vec::with_capacity(config.max_pages as usize),
        })
    }

    /// Pipeline configuration.
    pub fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// The underlying page pool and staging ring.
    pub fn pool(&self) -> &GpuPagePool {
        &self.pool
    }

    /// Mutable access to the page pool and staging ring.
    pub fn pool_mut(&mut self) -> &mut GpuPagePool {
        &mut self.pool
    }

    /// Validate `keys`, build logical→physical page table `i % pool_slots`, and write it to the
    /// device.
    fn prepare_run(&mut self, queue: &wgpu::Queue, keys: &[u32]) -> Result<usize, PageCacheError> {
        let pages = keys.len();
        if pages > self.config.max_pages as usize {
            return Err(PageCacheError::TooManyPages {
                pages: pages.min(u32::MAX as usize) as u32,
                max_pages: self.config.max_pages,
            });
        }
        if pages > 0 {
            self.table.clear();
            self.table
                .extend((0..pages).map(|i| (i as u32) % self.config.pool_slots));
            self.transform.set_page_table(queue, &self.table)?;
        }
        Ok(pages)
    }

    fn fetch_chunk(
        &mut self,
        keys: &[u32],
        base: usize,
        len: usize,
        fetcher: &mut dyn PageFetcher,
    ) -> Result<(), PageCacheError> {
        let page_bytes = self.config.page_bytes;
        for j in 0..len {
            let page_key = keys[base + j];
            let range = j * page_bytes..(j + 1) * page_bytes;
            fetcher
                .fetch(page_key, &mut self.chunk_buf[range])
                .map_err(|reason| PageCacheError::Fetch {
                    page: page_key,
                    reason,
                })?;
        }
        Ok(())
    }

    fn upload_chunk(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base: usize,
        len: usize,
    ) -> Result<(), PageCacheError> {
        let cfg = self.config;
        let uploads: Vec<(u32, &[u8])> = (0..len)
            .map(|j| {
                let slot = ((base + j) % cfg.pool_slots as usize) as u32;
                (
                    slot,
                    &self.chunk_buf[j * cfg.page_bytes..(j + 1) * cfg.page_bytes],
                )
            })
            .collect();
        self.pool.upload_pages_batch(device, queue, &uploads)
    }

    /// Serial pipeline: for each chunk, fetch pages on the host, upload them, submit the compute
    /// dispatch, read the chunk's outputs back (blocking until the GPU finishes), and only then
    /// start fetching the next chunk. No host work overlaps GPU work.
    pub fn serial(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys: &[u32],
        fetcher: &mut dyn PageFetcher,
    ) -> Result<PipelineOutcome, PageCacheError> {
        let start = Instant::now();
        let subs0 = self.pool.ring().submissions();
        let waits0 = self.pool.ring().stalls();
        let pages = self.prepare_run(queue, keys)?;
        let cfg = self.config;
        let chunk = cfg.chunk_pages as usize;
        let words_per_page = cfg.page_bytes / 4;
        let mut outputs = vec![0u32; pages * words_per_page];
        for base in (0..pages).step_by(chunk) {
            let len = (pages - base).min(chunk);
            self.fetch_chunk(keys, base, len, fetcher)?;
            self.upload_chunk(device, queue, base, len)?;
            self.transform.submit_range(
                device,
                queue,
                base as u32,
                len as u32,
                cfg.compute_rounds,
            )?;
            let part = self
                .transform
                .read_range(device, queue, base as u32, len as u32)?;
            let w0 = base * words_per_page;
            outputs[w0..w0 + part.len()].copy_from_slice(&part);
            // The readback waited for all submissions, so staging slots are idle again.
            self.pool.wait_idle(device);
        }
        let elapsed = start.elapsed();
        let ring_waits = self.pool.ring().stalls() - waits0;
        let submissions = self.pool.ring().submissions() - subs0;
        Ok(PipelineOutcome {
            outputs,
            elapsed,
            ring_waits,
            submissions,
        })
    }

    /// Overlapped pipeline: fetch chunk `c` on the host, hand it to the staging ring + page pool
    /// (async copy submissions; the host blocks only if the ring wraps onto a still-in-flight
    /// staging slot), submit the chunk's compute dispatch, and immediately fetch chunk `c+1`
    /// while the GPU copies/computes chunk `c`. A single readback at the end collects all
    /// outputs. Outputs are bit-identical to [`serial`](Self::serial).
    pub fn overlapped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys: &[u32],
        fetcher: &mut dyn PageFetcher,
    ) -> Result<PipelineOutcome, PageCacheError> {
        let start = Instant::now();
        let subs0 = self.pool.ring().submissions();
        let waits0 = self.pool.ring().stalls();
        let pages = self.prepare_run(queue, keys)?;
        let cfg = self.config;
        let chunk = cfg.chunk_pages as usize;
        for base in (0..pages).step_by(chunk) {
            let len = (pages - base).min(chunk);
            self.fetch_chunk(keys, base, len, fetcher)?;
            self.upload_chunk(device, queue, base, len)?;
            self.transform.submit_range(
                device,
                queue,
                base as u32,
                len as u32,
                cfg.compute_rounds,
            )?;
        }
        let outputs = self.transform.read_range(device, queue, 0, pages as u32)?;
        // The final readback polled `Maintain::Wait`; clear the now-completed staging tracking.
        self.pool.wait_idle(device);
        let elapsed = start.elapsed();
        let ring_waits = self.pool.ring().stalls() - waits0;
        let submissions = self.pool.ring().submissions() - subs0;
        Ok(PipelineOutcome {
            outputs,
            elapsed,
            ring_waits,
            submissions,
        })
    }

    /// Overlapped pipeline with a scoped background prefetch thread.
    ///
    /// A worker thread runs `fetcher.fetch` for the keys in order and delivers filled pages
    /// through a bounded channel holding at most `prefetch_depth` pages. The calling thread
    /// receives pages in order, uploads them through the staging ring, and submits compute while
    /// the worker is already fetching further pages. Outputs are bit-identical to
    /// [`serial`](Self::serial). If the fetcher fails, the error is returned for the first failing
    /// page and the worker is joined before returning.
    pub fn overlapped_prefetch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        keys: &[u32],
        fetcher: &mut dyn PageFetcher,
        prefetch_depth: usize,
    ) -> Result<PipelineOutcome, PageCacheError> {
        let start = Instant::now();
        let subs0 = self.pool.ring().submissions();
        let waits0 = self.pool.ring().stalls();
        let pages = self.prepare_run(queue, keys)?;
        let cfg = self.config;
        if pages == 0 {
            return Ok(PipelineOutcome {
                outputs: Vec::new(),
                elapsed: start.elapsed(),
                ring_waits: 0,
                submissions: 0,
            });
        }
        let chunk = cfg.chunk_pages as usize;
        let page_bytes = cfg.page_bytes;
        let depth = prefetch_depth.max(1);
        type FetchMsg = Result<(u32, Vec<u8>), (u32, String)>;
        let (tx, rx) = sync_channel::<FetchMsg>(depth);

        let outputs = std::thread::scope(|scope| -> Result<Vec<u32>, PageCacheError> {
            let worker = scope.spawn(move || {
                for &key in keys {
                    let mut buf = vec![0u8; page_bytes];
                    match fetcher.fetch(key, &mut buf) {
                        Ok(()) => {
                            if tx.send(Ok((key, buf))).is_err() {
                                return;
                            }
                        }
                        Err(reason) => {
                            let _ = tx.send(Err((key, reason)));
                            return;
                        }
                    }
                }
            });

            let consumed: Result<Vec<u32>, PageCacheError> = (|| {
                for base in (0..pages).step_by(chunk) {
                    let len = (pages - base).min(chunk);
                    let mut received: Vec<(u32, Vec<u8>)> = Vec::with_capacity(len);
                    for _ in 0..len {
                        let j = received.len();
                        match rx.recv() {
                            Ok(Ok((_key, data))) => {
                                let slot = ((base + j) % cfg.pool_slots as usize) as u32;
                                received.push((slot, data));
                            }
                            Ok(Err((page, reason))) => {
                                return Err(PageCacheError::Fetch { page, reason });
                            }
                            Err(_) => {
                                return Err(PageCacheError::Fetch {
                                    page: keys[base + j],
                                    reason: "prefetch worker terminated unexpectedly".to_string(),
                                });
                            }
                        }
                    }
                    let uploads: Vec<(u32, &[u8])> = received
                        .iter()
                        .map(|(slot, data)| (*slot, data.as_slice()))
                        .collect();
                    self.pool.upload_pages_batch(device, queue, &uploads)?;
                    self.transform.submit_range(
                        device,
                        queue,
                        base as u32,
                        len as u32,
                        cfg.compute_rounds,
                    )?;
                }
                self.transform.read_range(device, queue, 0, pages as u32)
            })();

            // Drop the receiver first so a worker that is blocked sending (or still fetching
            // after a consumer error) observes the closed channel and exits, then join it.
            drop(rx);
            let joined = worker.join();
            match (consumed, joined) {
                (Ok(outputs), Ok(())) => Ok(outputs),
                (Err(err), _) => Err(err),
                (Ok(_), Err(_)) => Err(PageCacheError::Fetch {
                    page: 0,
                    reason: "prefetch worker thread panicked".to_string(),
                }),
            }
        })?;

        self.pool.wait_idle(device);
        let elapsed = start.elapsed();
        let ring_waits = self.pool.ring().stalls() - waits0;
        let submissions = self.pool.ring().submissions() - subs0;
        Ok(PipelineOutcome {
            outputs,
            elapsed,
            ring_waits,
            submissions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_headless::{open, HeadlessGpu};

    fn test_gpu() -> Option<HeadlessGpu> {
        match open() {
            Some(gpu) => {
                eprintln!("page_cache test running on {}", gpu.label());
                Some(gpu)
            }
            None => {
                eprintln!("skipping page_cache GPU test: no usable wgpu adapter");
                None
            }
        }
    }

    fn pattern_page(tag: u32, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
            let word = tag
                .wrapping_mul(0x9E37_79B1)
                .wrapping_add(i as u32)
                .rotate_left(tag % 31)
                ^ 0xA5A5_5A5A;
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn expected_pipeline(keys: &[u32], cfg: &PipelineConfig, extra_rounds: u32) -> Vec<u32> {
        let mut page = vec![0u8; cfg.page_bytes];
        let mut out = Vec::with_capacity(keys.len() * cfg.page_bytes / 4);
        for &key in keys {
            fill_synthetic_page(key, &mut page, extra_rounds);
            out.extend(expected_transform_words(&page, cfg.compute_rounds));
        }
        out
    }

    #[test]
    fn staging_ring_cpu_validation() {
        // Pure host-side validation paths that do not need a device.
        assert!(matches!(
            validate_page_bytes(0),
            Err(PageCacheError::InvalidPageBytes(0))
        ));
        assert!(matches!(
            validate_page_bytes(6),
            Err(PageCacheError::InvalidPageBytes(6))
        ));
        assert!(matches!(
            validate_page_bytes(MAX_PAGE_BYTES + 4),
            Err(PageCacheError::PageTooLarge(_))
        ));
        assert!(validate_page_bytes(4).is_ok());
        assert!(validate_page_bytes(MAX_PAGE_BYTES).is_ok());
    }

    #[test]
    fn cpu_reference_transform_and_synthetic_fill() {
        // mix_word is rotl13 after the LCG step; check a known vector.
        assert_eq!(mix_word(0, 0), 0);
        let v = mix_word(0, 1);
        assert_eq!(v, 1_013_904_223u32.rotate_left(13));
        let mut page = vec![0u8; 16];
        fill_synthetic_page(7, &mut page, 0);
        let words: Vec<u32> = page
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        assert_eq!(words[0], synthetic_word(7, 0, 0));
        assert_eq!(words[3], synthetic_word(7, 3, 0));
        let transformed = expected_transform_words(&page, 3);
        for i in 0..4 {
            assert_eq!(transformed[i], mix_word(words[i], 3));
        }
        // Fetcher fills deterministically and rejects non-word destinations.
        let mut fetcher = MemoryPageFetcher::new(4);
        let mut a = vec![0u8; 32];
        let mut b = vec![0u8; 32];
        fetcher.fetch(9, &mut a).unwrap();
        fetcher.fetch(9, &mut b).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, {
            let mut c = vec![0u8; 32];
            fill_synthetic_page(9, &mut c, 4);
            c
        });
        assert!(fetcher.fetch(9, &mut [0u8; 6]).is_err());
    }

    #[test]
    fn staging_ring_wraps_tracks_submissions_and_waits() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let page_bytes = 256usize;
        let mut ring = StagingRing::new(device, page_bytes, 2).unwrap();
        assert_eq!(ring.slots(), 2);
        assert_eq!(ring.page_bytes(), page_bytes);
        let dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging-ring-dst"),
            size: 4 * page_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging-ring-readback"),
            size: 4 * page_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        for round in 0..5usize {
            let idx = ring.acquire(device).unwrap();
            assert_eq!(idx, round % 2, "ring should hand out slots round-robin");
            let data = pattern_page(round as u32 + 1, page_bytes);
            ring.write_slot(idx, &data).unwrap();
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("staging-ring-copy"),
            });
            encoder.copy_buffer_to_buffer(
                ring.staging_buffer(idx),
                0,
                &dst,
                ((round % 4) * page_bytes) as u64,
                page_bytes as u64,
            );
            let submission = queue.submit(Some(encoder.finish()));
            ring.mark_submitted(&[idx], submission);
        }
        assert_eq!(ring.submissions(), 5);
        // Rounds 2, 3, 4 each acquired a slot whose previous submission was still tracked.
        assert_eq!(ring.stalls(), 3);
        ring.wait_all(device);
        assert!(!ring.has_in_flight());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("staging-ring-download"),
        });
        encoder.copy_buffer_to_buffer(&dst, 0, &readback, 0, 4 * page_bytes as u64);
        queue.submit(Some(encoder.finish()));
        let bytes = read_mapped_buffer(device, &readback, 4 * page_bytes).unwrap();
        // Offset o holds the last round written there: offset 0 <- round 4, 1 <- round 1, etc.
        for (offset, round) in [(0usize, 4u32), (1, 1), (2, 2), (3, 3)] {
            let got = &bytes[offset * page_bytes..(offset + 1) * page_bytes];
            assert_eq!(
                got,
                &pattern_page(round + 1, page_bytes)[..],
                "offset {offset}"
            );
        }

        // Wrong host slice length is rejected without touching the ring.
        assert!(matches!(
            ring.write_slot(0, &[0u8; 8]),
            Err(PageCacheError::BadPageLength {
                len: 8,
                page_bytes: 256
            })
        ));
        assert!(matches!(
            StagingRing::new(device, 256, 0),
            Err(PageCacheError::NoStagingSlots)
        ));
        assert!(matches!(
            StagingRing::new(device, 0, 2),
            Err(PageCacheError::InvalidPageBytes(0))
        ));
    }

    #[test]
    fn page_pool_upload_download_roundtrip_and_ring_wrap() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        for page_bytes in [256usize, 4096, 65536] {
            let slots = 6u32;
            let mut pool = GpuPagePool::new(device, slots, page_bytes, 2).unwrap();
            assert_eq!(pool.page_bytes(), page_bytes);
            assert_eq!(pool.num_slots(), slots);

            // Batch upload larger than the staging ring depth (2), in a non-slot order.
            let order = [3u32, 1, 5, 0, 2];
            let pages: Vec<Vec<u8>> = order
                .iter()
                .map(|&slot| pattern_page(100 + slot + page_bytes as u32, page_bytes))
                .collect();
            let uploads: Vec<(u32, &[u8])> = order
                .iter()
                .copied()
                .zip(pages.iter().map(|p| p.as_slice()))
                .collect();
            pool.upload_pages_batch(device, queue, &uploads).unwrap();
            // 5 pages over a depth-2 ring: chunks [2, 2, 1] -> 2 waits on wrapped slots.
            assert!(pool.ring().stalls() >= 2, "stalls={}", pool.ring().stalls());
            for (&slot, expected) in order.iter().zip(pages.iter()) {
                let got = pool.download_page(device, queue, slot).unwrap();
                assert_eq!(&got, expected, "page_bytes={page_bytes} slot={slot}");
            }

            // Sequential single-page uploads wrapping the ring several times.
            for round in 0..9u32 {
                let slot = round % slots;
                let data = pattern_page(1000 + round, page_bytes);
                pool.upload_page(device, queue, slot, &data).unwrap();
            }
            for slot in 0..slots {
                // The last round that wrote `slot` was round = slot + 6 (for rounds 0..9).
                let last_round = (0..9u32).rev().find(|&r| r % slots == slot).unwrap();
                let expected = pattern_page(1000 + last_round, page_bytes);
                let got = pool.download_page(device, queue, slot).unwrap();
                assert_eq!(
                    got, expected,
                    "sequential page_bytes={page_bytes} slot={slot}"
                );
            }
            pool.wait_idle(device);
            assert!(!pool.ring().has_in_flight());
            assert_eq!(pool.slot_offset(2), 2 * page_bytes as u64);
        }
    }

    #[test]
    fn page_pool_upload_empty_batch_and_errors() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut pool = GpuPagePool::new(device, 4, 512, 2).unwrap();
        // Empty batch is a no-op.
        pool.upload_pages_batch(device, queue, &[]).unwrap();
        let good = pattern_page(1, 512);
        assert!(matches!(
            pool.upload_page(device, queue, 4, &good),
            Err(PageCacheError::SlotOutOfRange { slot: 4, slots: 4 })
        ));
        assert!(matches!(
            pool.upload_pages_batch(device, queue, &[(0, &good), (1, &good[..256])]),
            Err(PageCacheError::BadPageLength {
                len: 256,
                page_bytes: 512
            })
        ));
        // Validation happens before any staging write / submit, so nothing was queued.
        assert_eq!(pool.ring().submissions(), 0);
        assert!(matches!(
            pool.download_page(device, queue, 9),
            Err(PageCacheError::SlotOutOfRange { slot: 9, slots: 4 })
        ));
        assert!(matches!(
            GpuPagePool::new(device, 0, 512, 2),
            Err(PageCacheError::NoPageSlots)
        ));
        assert!(matches!(
            GpuPagePool::new(device, 4, 512, 0),
            Err(PageCacheError::NoStagingSlots)
        ));
        assert!(matches!(
            GpuPagePool::new(device, 4, 512 + 2, 2),
            Err(PageCacheError::InvalidPageBytes(_))
        ));
        assert!(matches!(
            GpuPagePool::new(device, 4, MAX_PAGE_BYTES + 4, 2),
            Err(PageCacheError::PageTooLarge(_))
        ));
    }

    #[test]
    fn page_transform_matches_cpu_reference() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        for (page_bytes, slots, max_pages) in [(256usize, 8u32, 12u32), (4096, 4, 8)] {
            let mut pool = GpuPagePool::new(device, slots, page_bytes, 2).unwrap();
            let mut transform =
                PageTransform::new(device, pool.pages_buffer(), max_pages, page_bytes).unwrap();
            assert_eq!(transform.max_pages(), max_pages);
            assert_eq!(transform.page_bytes(), page_bytes);

            let pages: Vec<Vec<u8>> = (0..slots)
                .map(|i| pattern_page(50 + i * 7, page_bytes))
                .collect();
            for (slot, data) in pages.iter().enumerate() {
                pool.upload_page(device, queue, slot as u32, data).unwrap();
            }
            // Page table exercises a non-identity mapping (and repeats physical slots).
            let table: Vec<u32> = match slots {
                8 => vec![0, 3, 7, 2, 5, 1, 6, 4, 0, 7, 3],
                _ => vec![2, 0, 3, 1, 2, 0],
            };
            for rounds in [0u32, 1, 9] {
                let got = transform.run(device, queue, &table, rounds).unwrap();
                let mut expected = Vec::new();
                for &slot in &table {
                    expected.extend(expected_transform_words(&pages[slot as usize], rounds));
                }
                assert_eq!(got, expected, "page_bytes={page_bytes} rounds={rounds}");
                assert_eq!(
                    transform.out_buffer().size(),
                    max_pages as u64 * page_bytes as u64
                );
            }

            // Range submission: compute only pages 2..5 and read only that range.
            transform.set_page_table(queue, &table).unwrap();
            transform.submit_range(device, queue, 2, 3, 4).unwrap();
            let got = transform.read_range(device, queue, 2, 3).unwrap();
            let mut expected = Vec::new();
            for &slot in &table[2..5] {
                expected.extend(expected_transform_words(&pages[slot as usize], 4));
            }
            assert_eq!(got, expected);

            // Zero-page range is a no-op returning an empty vector.
            assert!(transform
                .read_range(device, queue, 0, 0)
                .unwrap()
                .is_empty());
            transform.submit_range(device, queue, 0, 0, 4).unwrap();

            // Out-of-range submissions / tables are rejected.
            assert!(matches!(
                transform.set_page_table(queue, &vec![0u32; max_pages as usize + 1]),
                Err(PageCacheError::TooManyPages { .. })
            ));
            assert!(matches!(
                transform.submit_range(device, queue, max_pages - 1, 2, 1),
                Err(PageCacheError::TooManyPages { .. })
            ));
            assert!(matches!(
                transform.read_range(device, queue, max_pages, 1),
                Err(PageCacheError::TooManyPages { .. })
            ));
            assert!(matches!(
                PageTransform::new(device, pool.pages_buffer(), 0, page_bytes),
                Err(PageCacheError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn pipeline_modes_match_cpu_reference() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        // (page_bytes, pool_slots, staging_slots, max_pages, chunk_pages, compute_rounds, pages)
        let configs: &[(usize, u32, usize, u32, u32, u32, usize)] = &[
            (256, 16, 2, 64, 4, 3, 37), // P > pool_slots (slot reuse), chunk doesn't divide P
            (4096, 32, 4, 64, 8, 1, 64), // default page size, deep overlap
            (1024, 8, 1, 32, 1, 7, 20), // chunk 1, staging depth 1 (waits every page)
            (65536, 4, 2, 8, 2, 2, 7),  // 64 KiB pages, odd page count, slot reuse
            (4096, 64, 4, 32, 8, 5, 0), // empty run
        ];
        for &(
            page_bytes,
            pool_slots,
            staging_slots,
            max_pages,
            chunk_pages,
            compute_rounds,
            pages,
        ) in configs
        {
            let cfg = PipelineConfig {
                page_bytes,
                pool_slots,
                staging_slots,
                max_pages,
                chunk_pages,
                compute_rounds,
            };
            let mut pipeline = PagePipeline::new(device, cfg).unwrap();
            let keys: Vec<u32> = (0..pages)
                .map(|i| (i as u32).wrapping_mul(37).wrapping_add(1000))
                .collect();
            let extra_rounds = 5u32;
            let expected = expected_pipeline(&keys, &cfg, extra_rounds);
            let words_per_page = page_bytes / 4;

            let mut serial_fetcher = MemoryPageFetcher::new(extra_rounds);
            let serial = pipeline
                .serial(device, queue, &keys, &mut serial_fetcher)
                .unwrap();
            assert_eq!(serial.outputs.len(), pages * words_per_page);
            if pages > 0 {
                assert_eq!(serial.outputs, expected, "serial mismatch for cfg {cfg:?}");
            }

            let mut overlap_fetcher = MemoryPageFetcher::new(extra_rounds);
            let overlapped = pipeline
                .overlapped(device, queue, &keys, &mut overlap_fetcher)
                .unwrap();
            assert_eq!(
                overlapped.outputs, expected,
                "overlapped mismatch for cfg {cfg:?}"
            );

            let mut prefetch_fetcher = MemoryPageFetcher::new(extra_rounds);
            let prefetched = pipeline
                .overlapped_prefetch(device, queue, &keys, &mut prefetch_fetcher, 3)
                .unwrap();
            assert_eq!(
                prefetched.outputs, expected,
                "prefetch mismatch for cfg {cfg:?}"
            );

            if pages > 0 {
                // The staging ring must be drained after every mode, and all modes must have
                // issued upload submissions (one per ring-sized chunk of pages).
                let expected_submissions: u64 = (0..pages)
                    .step_by(chunk_pages as usize)
                    .map(|base| {
                        let len = (pages - base).min(chunk_pages as usize);
                        len.div_ceil(staging_slots) as u64
                    })
                    .sum();
                assert!(!pipeline.pool().ring().has_in_flight());
                assert_eq!(overlapped.submissions, expected_submissions);
                assert_eq!(prefetched.submissions, expected_submissions);
                assert_eq!(serial.submissions, expected_submissions);
                // Ring waits only occur when a staging slot is reused while its previous copy
                // submission is still tracked, so each page contributes at most one wait.
                assert!(overlapped.ring_waits <= pages as u64);
            }
        }
    }

    /// Fetcher that fails for one specific page key and otherwise fills pages.
    struct FlakyFetcher {
        fail_key: u32,
        inner: MemoryPageFetcher,
    }

    impl PageFetcher for FlakyFetcher {
        fn fetch(&mut self, page_key: u32, dst: &mut [u8]) -> Result<(), String> {
            if page_key == self.fail_key {
                return Err("synthetic disk read error".to_string());
            }
            self.inner.fetch(page_key, dst)
        }
    }

    #[test]
    fn pipeline_fetch_error_propagates_and_pipeline_recovers() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let cfg = PipelineConfig {
            page_bytes: 1024,
            pool_slots: 8,
            staging_slots: 2,
            max_pages: 32,
            chunk_pages: 4,
            compute_rounds: 2,
        };
        let mut pipeline = PagePipeline::new(device, cfg).unwrap();
        let keys: Vec<u32> = (0..12).collect();
        let fail_key = 9u32;

        let mut flaky = FlakyFetcher {
            fail_key,
            inner: MemoryPageFetcher::new(3),
        };
        let err = pipeline
            .serial(device, queue, &keys, &mut flaky)
            .unwrap_err();
        assert!(
            matches!(err, PageCacheError::Fetch { page, .. } if page == fail_key),
            "{err}"
        );

        let mut flaky = FlakyFetcher {
            fail_key,
            inner: MemoryPageFetcher::new(3),
        };
        let err = pipeline
            .overlapped(device, queue, &keys, &mut flaky)
            .unwrap_err();
        assert!(
            matches!(err, PageCacheError::Fetch { page, .. } if page == fail_key),
            "{err}"
        );

        let mut flaky = FlakyFetcher {
            fail_key,
            inner: MemoryPageFetcher::new(3),
        };
        let err = pipeline
            .overlapped_prefetch(device, queue, &keys, &mut flaky, 4)
            .unwrap_err();
        assert!(
            matches!(err, PageCacheError::Fetch { page, .. } if page == fail_key),
            "{err}"
        );

        // The pipeline is reusable after errors in every mode.
        let expected = expected_pipeline(&keys, &cfg, 3);
        let mut good = MemoryPageFetcher::new(3);
        let outcome = pipeline
            .overlapped(device, queue, &keys, &mut good)
            .unwrap();
        assert_eq!(outcome.outputs, expected);
        let mut good = MemoryPageFetcher::new(3);
        let outcome = pipeline
            .overlapped_prefetch(device, queue, &keys, &mut good, 2)
            .unwrap();
        assert_eq!(outcome.outputs, expected);
    }

    #[test]
    fn pipeline_config_validation_and_page_limit() {
        let Some(gpu) = test_gpu() else { return };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let base = PipelineConfig::default();
        let mut bad = base;
        bad.page_bytes = 4098;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::InvalidPageBytes(_))
        ));
        let mut bad = base;
        bad.pool_slots = 0;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::NoPageSlots)
        ));
        let mut bad = base;
        bad.staging_slots = 0;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::NoStagingSlots)
        ));
        let mut bad = base;
        bad.max_pages = 0;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::InvalidConfig(_))
        ));
        let mut bad = base;
        bad.chunk_pages = 0;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::InvalidConfig(_))
        ));
        let mut bad = base;
        bad.chunk_pages = bad.pool_slots + 1;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::InvalidConfig(_))
        ));
        let mut bad = base;
        bad.chunk_pages = bad.max_pages + 1;
        bad.pool_slots = bad.chunk_pages;
        assert!(matches!(
            PagePipeline::new(device, bad),
            Err(PageCacheError::InvalidConfig(_))
        ));

        let mut cfg = base;
        cfg.page_bytes = 256;
        cfg.pool_slots = 4;
        cfg.staging_slots = 2;
        cfg.max_pages = 4;
        cfg.chunk_pages = 2;
        cfg.compute_rounds = 1;
        let mut pipeline = PagePipeline::new(device, cfg).unwrap();
        assert_eq!(*pipeline.config(), cfg);
        let too_many = [1u32, 2, 3, 4, 5];
        let mut fetcher = MemoryPageFetcher::default();
        assert!(matches!(
            pipeline.serial(device, queue, &too_many, &mut fetcher),
            Err(PageCacheError::TooManyPages {
                pages: 5,
                max_pages: 4
            })
        ));
        assert!(matches!(
            pipeline.overlapped(device, queue, &too_many, &mut fetcher),
            Err(PageCacheError::TooManyPages {
                pages: 5,
                max_pages: 4
            })
        ));
        assert!(matches!(
            pipeline.overlapped_prefetch(device, queue, &too_many, &mut fetcher, 2),
            Err(PageCacheError::TooManyPages {
                pages: 5,
                max_pages: 4
            })
        ));
        // Exactly max_pages works and produces the right output.
        let keys = [1u32, 2, 3, 4];
        let expected = expected_pipeline(&keys, &cfg, 0);
        let outcome = pipeline
            .overlapped(device, queue, &keys, &mut fetcher)
            .unwrap();
        assert_eq!(outcome.outputs, expected);
    }
}
