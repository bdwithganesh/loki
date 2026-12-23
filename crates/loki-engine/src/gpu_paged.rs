//! GPU transport for the paged / streamed KV cache.
//!
//! Owns the GPU page-pool buffer, the logical->physical page table, paged
//! compute pipelines, a [`StagingRing`] for uploads, a batched readback buffer
//! for downloads and the host-authoritative [`KvPageManager`] behind one mutex.
//! The mutex is held by the caller across ensure + mark_dirty + encode + submit
//! so residency transitions and queue order stay consistent.

use std::path::PathBuf;
use std::sync::{mpsc, Mutex, MutexGuard};

use bytemuck::{Pod, Zeroable};
use loki_io::AlignedBuffer;

use crate::config::{KvCacheType, ModelConfig};
use crate::kv_page::{
    unique_container_paths, KvContainer, KvContainerHeader, KvPageIo, KvPageLayout, KvPageManager,
    KvPagingRequest, KvPagingStats, RestoreRowsPlan, SnapshotRowsPlan, DEFAULT_PAGE_KIB,
    MAX_PAGE_KIB, MIN_PAGE_KIB,
};
use crate::page_cache::StagingRing;
use crate::EngineError;

use super::{make_pipeline, ReadbackUnmap};

/// Byte budget per auxiliary buffer class (staging ring / readback) so large
/// pages do not allocate up to 16 x 16 MiB staging + 16 x 16 MiB readback.
pub(crate) const AUX_BYTE_BUDGET: u64 = 1024 * 1024;
pub(crate) const STAGING_MAX_SLOTS: usize = 16;
pub(crate) const READBACK_MAX_PAGES: u32 = 16;

#[derive(Debug, Clone, Copy)]
pub(crate) struct PagedLimits {
    pub max_buffer_size: u64,
    pub max_binding_size: u64,
}

impl PagedLimits {
    pub fn from_device(device: &wgpu::Device) -> Self {
        let limits = device.limits();
        Self {
            max_buffer_size: limits.max_buffer_size,
            max_binding_size: limits.max_storage_buffer_binding_size as u64,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PagedKvPlan {
    pub layout: KvPageLayout,
    pub pages_per_layer: u32,
    pub logical_pages: u32,
    pub pool_pages: u32,
    pub pool_bytes: u64,
    pub table_bytes: u64,
    pub staging_slots: usize,
    pub readback_pages: u32,
    pub readback_bytes: u64,
}

impl PagedKvPlan {
    /// Total auxiliary GPU buffer bytes (staging ring + readback) in addition
    /// to the page pool and page table.
    #[cfg(test)]
    pub fn aux_bytes(&self) -> u64 {
        self.staging_slots as u64 * u64::from(self.layout.page_bytes) + self.readback_bytes
    }
}

/// Pure paged-KV pool/table/aux planning and validation (unit-testable).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_paged_kv(
    cfg: &ModelConfig,
    kv_type: KvCacheType,
    capacity: usize,
    gpu_layers: u32,
    slots: u32,
    req: &KvPagingRequest,
    limits: PagedLimits,
) -> Result<PagedKvPlan, String> {
    if gpu_layers == 0 || slots == 0 {
        return Err("KV paging requires at least one GPU layer and one slot".to_string());
    }
    let _ = u32::try_from(capacity)
        .map_err(|_| "KV paging: context capacity exceeds u32".to_string())?;
    let page_kib = req.page_kib.unwrap_or(DEFAULT_PAGE_KIB);
    if !(MIN_PAGE_KIB..=MAX_PAGE_KIB).contains(&page_kib) {
        return Err(format!(
            "KV paging: --kv-page-kib must be between {MIN_PAGE_KIB} and {MAX_PAGE_KIB} KiB, got {page_kib}"
        ));
    }
    let target_bytes = page_kib as usize * 1024;
    let layout = KvPageLayout::for_model(cfg, kv_type, capacity, target_bytes)
        .map_err(|e| format!("KV paging: {e}"))?;
    let pages_per_layer = layout.pages_per_layer(capacity);
    let pages_per_slot = pages_per_layer
        .checked_mul(gpu_layers)
        .ok_or_else(|| "KV paging: pages per slot overflow".to_string())?;
    let logical_pages = pages_per_slot
        .checked_mul(slots)
        .ok_or_else(|| "KV paging: logical page count overflow".to_string())?;
    let page_bytes = u64::from(layout.page_bytes);
    let requested_pool_pages = if let Some(pool_pages) = req.pool_pages {
        if pool_pages == 0 || pool_pages < pages_per_layer {
            return Err(format!(
                "KV paging: pool page count {pool_pages} is below pages_per_layer={pages_per_layer}"
            ));
        }
        pool_pages
    } else if let Some(pool_mib) = req.pool_mib {
        if pool_mib == 0 {
            return Err("KV paging: --kv-pool-mib must be positive".to_string());
        }
        let budget_bytes = pool_mib
            .checked_mul(1024 * 1024)
            .ok_or_else(|| "KV paging: pool size overflow".to_string())?;
        let pages = budget_bytes / page_bytes;
        let pages_u32 = u32::try_from(pages).unwrap_or(u32::MAX);
        if pages_u32 < pages_per_layer {
            return Err(format!(
                "KV paging: a {pool_mib} MiB pool holds {pages_u32} pages of {} KiB, but at least pages_per_layer={pages_per_layer} pages are required; raise --kv-pool-mib",
                layout.page_bytes / 1024
            ));
        }
        pages_u32
    } else {
        logical_pages
    };
    let effective_pool_pages = requested_pool_pages.min(logical_pages);
    if effective_pool_pages < pages_per_layer {
        return Err(format!(
            "KV paging: pool has {effective_pool_pages} pages but pages_per_layer={pages_per_layer} are required"
        ));
    }
    if page_bytes > limits.max_buffer_size {
        return Err(format!(
            "KV paging: page size {} KiB is above the GPU buffer limit (max buffer {} KiB); lower --kv-page-kib",
            layout.page_bytes / 1024,
            limits.max_buffer_size / 1024
        ));
    }
    let pool_bytes = u64::from(effective_pool_pages) * page_bytes;
    if pool_bytes > limits.max_buffer_size || pool_bytes > limits.max_binding_size {
        return Err(format!(
            "KV paging: pool of {effective_pool_pages} pages with {} KiB pages needs {} MiB, above the GPU buffer limit; lower --kv-pool-mib (or --kv-page-kib)",
            layout.page_bytes / 1024,
            pool_bytes / (1024 * 1024)
        ));
    }
    let pool_words = u64::from(effective_pool_pages) * u64::from(layout.page_words);
    if pool_words > u64::from(u32::MAX) {
        return Err(
            "KV paging: pool exceeds 32-bit word addressing; lower --kv-pool-mib".to_string(),
        );
    }
    let table_bytes = u64::from(logical_pages) * 4;
    if table_bytes == 0
        || table_bytes > limits.max_buffer_size
        || table_bytes > limits.max_binding_size
    {
        return Err(format!(
            "KV paging: page table needs {} bytes, above GPU buffer limits",
            table_bytes
        ));
    }
    let aux_cap = (AUX_BYTE_BUDGET / page_bytes).max(1);
    let staging_slots = aux_cap.min(STAGING_MAX_SLOTS as u64).max(1) as usize;
    let readback_pages = aux_cap
        .min(u64::from(READBACK_MAX_PAGES))
        .min(u64::from(effective_pool_pages))
        .min((limits.max_buffer_size / page_bytes).max(1))
        .max(1) as u32;
    let readback_bytes = u64::from(readback_pages) * page_bytes;
    debug_assert!(readback_bytes <= limits.max_buffer_size);
    Ok(PagedKvPlan {
        layout,
        pages_per_layer,
        logical_pages,
        pool_pages: effective_pool_pages,
        pool_bytes,
        table_bytes,
        staging_slots,
        readback_pages,
        readback_bytes,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PagedAttnParams {
    pub q_off: u32,
    pub scores_off: u32,
    pub out_off: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub group_size: u32,
    pub score_stride: u32,
    pub scale: f32,
    pub token: u32,
    pub table_base: u32,
    pub k_words_tok: u32,
    pub v_words_tok: u32,
    pub n_head_kv: u32,
    pub page_words: u32,
    pub page_shift: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PagedStoreParams {
    pub q_off: u32,
    pub k_off: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub value_len: u32,
    pub rope_dim: u32,
    pub freq_off: u32,
    pub attn_factor: f32,
    pub v_in: u32,
    pub table_base: u32,
    pub k_words_tok: u32,
    pub v_words_tok: u32,
    pub page_words: u32,
    pub page_shift: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PagedKvStoreParams {
    pub k_in: u32,
    pub v_in: u32,
    pub k_words_tok: u32,
    pub v_words_tok: u32,
    pub n_head_kv: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub table_base: u32,
    pub page_words: u32,
    pub page_shift: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
    pub _pad4: u32,
    pub _pad5: u32,
}

const _: () = assert!(std::mem::size_of::<PagedAttnParams>() == 64);
const _: () = assert!(std::mem::size_of::<PagedStoreParams>() == 64);
const _: () = assert!(std::mem::size_of::<PagedKvStoreParams>() == 64);
const _: () = assert!(std::mem::size_of::<KvPageLayout>() > 0);

pub(crate) struct PagedPipelines {
    pub rope_kv: wgpu::ComputePipeline,
    pub attn: wgpu::ComputePipeline,
    pub kv_batch: wgpu::ComputePipeline,
    pub attn_batch: wgpu::ComputePipeline,
}

struct PagedIo {
    ring: StagingRing,
    readback: wgpu::Buffer,
    readback_pages: u32,
    page_bytes: u32,
    pool_pages: u32,
    logical_pages: u32,
    manager: Option<KvPageManager>,
}

/// Shared paged KV state owned by `GpuShared`.
pub(crate) struct PagedKv {
    pub layout: KvPageLayout,
    pub pages: wgpu::Buffer,
    pub table: wgpu::Buffer,
    pub pipelines: PagedPipelines,
    io: Mutex<PagedIo>,
    /// Last committed statistics snapshot maintained separately so `/props`
    /// never blocks on the paged I/O mutex.
    stats_cache: Mutex<KvPagingStats>,
    pub gpu_layers: u32,
    pub pages_per_layer: u32,
    pub pool_pages: u32,
    pub staging_slots: usize,
    pub readback_pages: u32,
    pub dir: PathBuf,
    pub data_path: PathBuf,
    pub meta_path: PathBuf,
}

/// Failure from a paged restore. `slot_invalidated` is false only when
/// validation rejected the request before any state was touched; once restore
/// begins, any failure invalidates the slot's pages and requires the caller to
/// reset runner position and clear cached tokens.
#[derive(Debug)]
pub(crate) struct PagedRestoreError {
    pub error: EngineError,
    pub slot_invalidated: bool,
}

/// GPU transport implementing the host manager's I/O seam.
pub(crate) struct GpuPageIo<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pages: &'a wgpu::Buffer,
    table: &'a wgpu::Buffer,
    ring: &'a mut StagingRing,
    readback: &'a wgpu::Buffer,
    readback_pages: u32,
    page_bytes: usize,
    pool_pages: u32,
    logical_pages: u32,
}

impl GpuPageIo<'_> {
    fn check_slot(&self, slot: u32) -> Result<(), String> {
        if slot >= self.pool_pages {
            return Err(format!(
                "KV page pool slot {slot} out of range (pool has {})",
                self.pool_pages
            ));
        }
        Ok(())
    }
}

impl KvPageIo for GpuPageIo<'_> {
    fn upload(&mut self, uploads: &[(u32, &[u8])]) -> Result<(), String> {
        if uploads.is_empty() {
            return Ok(());
        }
        for &(slot, data) in uploads {
            self.check_slot(slot)?;
            if data.len() != self.page_bytes {
                return Err(format!(
                    "KV page upload length {} does not match page size {}",
                    data.len(),
                    self.page_bytes
                ));
            }
        }
        let depth = self.ring.slots();
        for chunk in uploads.chunks(depth) {
            let mut acquired: Vec<(usize, u32)> = Vec::with_capacity(chunk.len());
            for &(slot, data) in chunk {
                let idx = self
                    .ring
                    .acquire(self.device)
                    .map_err(|e| format!("KV staging acquire failed: {e}"))?;
                self.ring
                    .write_slot(idx, data)
                    .map_err(|e| format!("KV staging write failed: {e}"))?;
                acquired.push((idx, slot));
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-paged-kv-upload"),
                });
            for &(idx, slot) in &acquired {
                encoder.copy_buffer_to_buffer(
                    self.ring.staging_buffer(idx),
                    0,
                    self.pages,
                    u64::from(slot) * self.page_bytes as u64,
                    self.page_bytes as u64,
                );
            }
            let submission = self.queue.submit(Some(encoder.finish()));
            let indices: Vec<usize> = acquired.iter().map(|&(idx, _)| idx).collect();
            self.ring.mark_submitted(&indices, submission);
        }
        Ok(())
    }

    fn download(&mut self, slots: &[u32], dst: &mut [AlignedBuffer]) -> Result<(), String> {
        if slots.len() != dst.len() {
            return Err(format!(
                "KV page download has {} slots but {} buffers",
                slots.len(),
                dst.len()
            ));
        }
        if slots.is_empty() {
            return Ok(());
        }
        for (&slot, buf) in slots.iter().zip(dst.iter()) {
            self.check_slot(slot)?;
            if buf.blocks() * loki_io::BLOCK_SIZE < self.page_bytes {
                return Err(format!(
                    "KV download buffer has {} bytes, need {}",
                    buf.blocks() * loki_io::BLOCK_SIZE,
                    self.page_bytes
                ));
            }
        }
        let chunk_pages = self.readback_pages.max(1) as usize;
        for (chunk_idx, chunk) in slots.chunks(chunk_pages).enumerate() {
            let base_idx = chunk_idx * chunk_pages;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("loki-paged-kv-download"),
                });
            for (i, &slot) in chunk.iter().enumerate() {
                encoder.copy_buffer_to_buffer(
                    self.pages,
                    u64::from(slot) * self.page_bytes as u64,
                    self.readback,
                    (i * self.page_bytes) as u64,
                    self.page_bytes as u64,
                );
            }
            self.queue.submit(Some(encoder.finish()));
            let bytes = chunk.len() * self.page_bytes;
            let (tx, rx) = mpsc::channel();
            self.readback
                .slice(..bytes as u64)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let _ = self.device.poll(wgpu::Maintain::Wait);
            let res = rx
                .recv()
                .map_err(|_| "KV page readback map callback dropped".to_string())?;
            res.map_err(|e| format!("KV page readback map failed: {e}"))?;
            // RAII unmap: a panic while copying mapped bytes must not leave the
            // readback buffer mapped (future maps would panic wgpu validation).
            let _unmap = ReadbackUnmap {
                buffer: self.readback,
            };
            let data = self.readback.slice(..bytes as u64).get_mapped_range();
            for (i, dst_buf) in dst[base_idx..base_idx + chunk.len()].iter_mut().enumerate() {
                let off = i * self.page_bytes;
                dst_buf.as_mut_slice()[..self.page_bytes]
                    .copy_from_slice(&data[off..off + self.page_bytes]);
            }
            drop(data);
        }
        Ok(())
    }

    fn write_table(&mut self, entries: &[(u32, u32)]) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut sorted = entries.to_vec();
        sorted.sort_unstable_by_key(|&(logical, _)| logical);
        for &(logical, physical) in &sorted {
            if logical >= self.logical_pages {
                return Err(format!(
                    "KV page-table index {logical} out of range ({})",
                    self.logical_pages
                ));
            }
            self.check_slot(physical)?;
        }
        let mut i = 0usize;
        while i < sorted.len() {
            let start = sorted[i].0;
            let mut vals: Vec<u32> = Vec::new();
            let mut expect = start;
            while i < sorted.len() && sorted[i].0 == expect {
                vals.push(sorted[i].1);
                expect += 1;
                i += 1;
            }
            self.queue.write_buffer(
                self.table,
                u64::from(start) * 4,
                bytemuck::cast_slice(&vals),
            );
        }
        Ok(())
    }
}

impl PagedKv {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        solo_layout: &wgpu::PipelineLayout,
        batch_layout: &wgpu::PipelineLayout,
        cfg: &ModelConfig,
        kv_type: KvCacheType,
        capacity: usize,
        gpu_layers: u32,
        slots: u32,
        fingerprint: u64,
        req: &KvPagingRequest,
    ) -> Result<Self, String> {
        if req.dir.as_os_str().is_empty() {
            return Err("KV paging requires a non-empty --kv-page-dir".to_string());
        }
        let plan = plan_paged_kv(
            cfg,
            kv_type,
            capacity,
            gpu_layers,
            slots,
            req,
            PagedLimits::from_device(device),
        )?;
        let PagedKvPlan {
            layout,
            pages_per_layer,
            logical_pages,
            pool_pages: effective_pool_pages,
            pool_bytes,
            table_bytes,
            staging_slots,
            readback_pages,
            readback_bytes,
        } = plan;
        let capacity_u32 = u32::try_from(capacity)
            .map_err(|_| "KV paging: context capacity exceeds u32".to_string())?;
        let pages = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-paged-kv-pages"),
            size: pool_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-paged-kv-table"),
            size: table_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ring = StagingRing::new(device, layout.page_bytes as usize, staging_slots)
            .map_err(|e| format!("KV paging: staging ring creation failed: {e}"))?;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loki-paged-kv-readback"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (rope_src, attn_src, kv_batch_src, attn_batch_src) = match kv_type {
            KvCacheType::F16 => (
                include_str!("shaders/rope_kv_store_paged.wgsl"),
                include_str!("shaders/attn_fused_paged.wgsl"),
                include_str!("shaders/kv_store_batch_paged.wgsl"),
                include_str!("shaders/attn_batch_paged.wgsl"),
            ),
            KvCacheType::Int8 => (
                include_str!("shaders/rope_kv_store_i8_paged.wgsl"),
                include_str!("shaders/attn_fused_i8_paged.wgsl"),
                include_str!("shaders/kv_store_batch_i8_paged.wgsl"),
                include_str!("shaders/attn_batch_i8_paged.wgsl"),
            ),
            KvCacheType::F32 => unreachable!("paged GPU KV cache rejects f32"),
        };
        let pipelines = PagedPipelines {
            rope_kv: make_pipeline(device, solo_layout, "loki-paged-rope-kv", rope_src),
            attn: make_pipeline(device, solo_layout, "loki-paged-attn", attn_src),
            kv_batch: make_pipeline(device, batch_layout, "loki-paged-kv-batch", kv_batch_src),
            attn_batch: make_pipeline(
                device,
                batch_layout,
                "loki-paged-attn-batch",
                attn_batch_src,
            ),
        };

        std::fs::create_dir_all(&req.dir).map_err(|e| {
            format!(
                "KV paging: failed to create directory '{}': {e}",
                req.dir.display()
            )
        })?;
        let (data_path, meta_path) = unique_container_paths(&req.dir, fingerprint);
        let header = KvContainerHeader {
            fingerprint,
            slots,
            gpu_layers,
            capacity: capacity_u32,
            pool_pages: effective_pool_pages,
        };
        let container =
            KvContainer::create_file(&data_path, &meta_path, layout, logical_pages, &header)
                .map_err(|e| e.to_string())?;
        let manager = match KvPageManager::new(
            layout,
            gpu_layers,
            slots,
            capacity,
            effective_pool_pages,
            container,
        ) {
            Ok(m) => m,
            Err(e) => {
                let _ = std::fs::remove_file(&data_path);
                let _ = std::fs::remove_file(&meta_path);
                return Err(e.to_string());
            }
        };

        let initial_stats = manager.stats();
        Ok(Self {
            layout,
            pages,
            table,
            pipelines,
            io: Mutex::new(PagedIo {
                ring,
                readback,
                readback_pages,
                page_bytes: layout.page_bytes,
                pool_pages: effective_pool_pages,
                logical_pages,
                manager: Some(manager),
            }),
            stats_cache: Mutex::new(initial_stats),
            gpu_layers,
            pages_per_layer,
            pool_pages: effective_pool_pages,
            staging_slots,
            readback_pages,
            dir: req.dir.clone(),
            data_path,
            meta_path,
        })
    }

    pub fn table_base(&self, slot: u32, layer: u32) -> u32 {
        self.layout
            .table_base(slot, layer, self.pages_per_layer, self.gpu_layers)
    }

    /// Total auxiliary GPU bytes (staging ring + readback) in addition to the
    /// page pool and page table.
    pub fn aux_bytes(&self) -> u64 {
        (self.staging_slots as u64 + u64::from(self.readback_pages))
            * u64::from(self.layout.page_bytes)
    }

    fn publish_manager_stats(&self, stats: KvPagingStats) {
        *self.stats_cache.lock().unwrap_or_else(|e| e.into_inner()) = stats;
    }

    /// Non-blocking statistics snapshot: uses `try_lock` on the paged I/O
    /// mutex (never waits on long page I/O) and falls back to the cached
    /// last-committed stats; surfaces poisoned state/error.
    pub fn stats(&self) -> KvPagingStats {
        match self.io.try_lock() {
            Ok(guard) => {
                let stats = guard
                    .manager
                    .as_ref()
                    .map(|m| m.stats())
                    .unwrap_or_default();
                self.publish_manager_stats(stats.clone());
                stats
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut guard = e.into_inner();
                if let Some(manager) = guard.manager.as_mut() {
                    manager.poison_external("paged KV I/O mutex was poisoned by an earlier panic");
                }
                let stats = guard
                    .manager
                    .as_ref()
                    .map(|m| m.stats())
                    .unwrap_or_default();
                self.publish_manager_stats(stats.clone());
                stats
            }
            Err(std::sync::TryLockError::WouldBlock) => self
                .stats_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }

    pub fn lock(&self) -> PagedLock<'_> {
        let guard = match self.io.lock() {
            Ok(guard) => guard,
            Err(e) => {
                let mut guard = e.into_inner();
                if let Some(manager) = guard.manager.as_mut() {
                    manager.poison_external("paged KV I/O mutex was poisoned by an earlier panic");
                    let stats = manager.stats();
                    self.publish_manager_stats(stats);
                }
                guard
            }
        };
        PagedLock {
            paged: self,
            inner: guard,
        }
    }

    /// Export `rows` canonical KV payload rows, acquiring the paged lock per
    /// layer so other slots can interleave between layers (slots are reserved
    /// busy by the caller, so this slot's data stays stable).
    pub fn snapshot_rows(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        rows: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let plan = {
            let mut lock = self.lock();
            lock.validate_snapshot_rows(slot, rows)?
        };
        if plan.total == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; plan.total];
        for layer in 0..self.gpu_layers {
            let bufs = {
                let mut lock = self.lock();
                lock.snapshot_layer_buffers(device, queue, slot, rows, layer)?
            };
            let start = layer as usize * plan.layer_bytes;
            let dst = &mut out[start..start + plan.layer_bytes];
            for (page_idx, buf) in bufs.iter().enumerate() {
                self.layout
                    .scatter_page_to_canonical(page_idx as u32, buf.as_slice(), rows, dst);
            }
        }
        Ok(out)
    }

    /// Restore canonical payload rows into `slot`. Validation happens before
    /// any mutation (errors return `slot_invalidated: false`); once restore
    /// starts, the slot is invalidated and any later failure returns
    /// `slot_invalidated: true` so the caller resets runner position and
    /// clears cached tokens. The paged lock is released between layers.
    pub fn restore_rows(
        &self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), PagedRestoreError> {
        let plan = {
            let mut lock = self.lock();
            match lock.validate_restore_rows(slot, rows, payload) {
                Ok(plan) => plan,
                Err(error) => {
                    return Err(PagedRestoreError {
                        error,
                        slot_invalidated: false,
                    })
                }
            }
        };
        if let Err(error) = {
            let mut lock = self.lock();
            lock.begin_restore(slot)
        } {
            let mut lock = self.lock();
            lock.abort_restore(slot);
            return Err(PagedRestoreError {
                error,
                slot_invalidated: true,
            });
        }
        let result = (|| -> Result<(), EngineError> {
            if rows > 0 {
                let page_bytes = self.layout.page_bytes as usize;
                for layer in 0..self.gpu_layers {
                    let lp = &payload[layer as usize * plan.layer_bytes
                        ..(layer as usize + 1) * plan.layer_bytes];
                    let mut bufs: Vec<AlignedBuffer> = Vec::with_capacity(plan.pages_used);
                    for page in 0..plan.pages_used {
                        let mut buf =
                            AlignedBuffer::try_new_blocks(self.layout.blocks_per_page as usize)
                                .map_err(|e| {
                                    EngineError::KvPaging(format!(
                                        "KV restore host allocation failed: {e}"
                                    ))
                                })?;
                        buf.fill(0);
                        self.layout.gather_page_from_canonical(
                            page as u32,
                            rows,
                            lp,
                            &mut buf.as_mut_slice()[..page_bytes],
                        );
                        bufs.push(buf);
                    }
                    let mut lock = self.lock();
                    lock.write_restore_layer(slot, layer as u32, rows, &mut bufs)?;
                }
            }
            let mut lock = self.lock();
            lock.finish_restore(slot, rows)
        })();
        if let Err(error) = result {
            let mut lock = self.lock();
            lock.abort_restore(slot);
            return Err(PagedRestoreError {
                error,
                slot_invalidated: true,
            });
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_poison_io_mutex(&self) {
        let io = &self.io;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = io.lock().unwrap();
            panic!("injected paged io panic");
        }));
    }

    #[cfg(test)]
    pub(crate) fn test_panic_inside_lock(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lock = self.lock();
            panic!("injected paged operation panic");
        }));
    }

    #[cfg(test)]
    pub(crate) fn set_test_restore_write_failure(&self, after_layer: Option<u32>) {
        let mut guard = self.io.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(manager) = guard.manager.as_mut() {
            manager.set_test_fail_restore_write(after_layer);
        }
    }
}

impl Drop for PagedKv {
    fn drop(&mut self) {
        {
            let mut guard = self.io.lock().unwrap_or_else(|e| e.into_inner());
            // Dropping the manager closes the container file handle (and any
            // backend resources) before the files are removed below.
            if let Some(manager) = guard.manager.take() {
                drop(manager);
            }
        }
        if std::env::var_os("LOKI_KEEP_KV_PAGES").as_deref() != Some(std::ffi::OsStr::new("1")) {
            let _ = std::fs::remove_file(&self.data_path);
            let _ = std::fs::remove_file(&self.meta_path);
        }
    }
}

/// Locked access to the page manager + GPU transport. Held across
/// ensure/mark/encode/submit so residency changes stay ordered with the queue.
pub(crate) struct PagedLock<'a> {
    paged: &'a PagedKv,
    inner: MutexGuard<'a, PagedIo>,
}

impl Drop for PagedLock<'_> {
    fn drop(&mut self) {
        if let Some(manager) = self.inner.manager.as_mut() {
            if std::thread::panicking() {
                manager
                    .poison_external("paged KV operation panicked while holding the page manager");
            }
            let stats = manager.stats();
            self.paged.publish_manager_stats(stats);
        }
    }
}

impl PagedLock<'_> {
    fn publish(&self) {
        if let Some(manager) = self.inner.manager.as_ref() {
            let stats = manager.stats();
            self.paged.publish_manager_stats(stats);
        }
    }

    pub fn resident_mode_fits(&self, gpu_layers: u32, last_pos: usize) -> bool {
        self.inner
            .manager
            .as_ref()
            .map(|m| m.resident_mode_fits(gpu_layers, last_pos))
            .unwrap_or(false)
    }

    fn with_io<R>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        f: impl FnOnce(&mut KvPageManager, &mut GpuPageIo<'_>) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let paged = self.paged;
        let PagedIo {
            ring,
            readback,
            readback_pages,
            page_bytes,
            pool_pages,
            logical_pages,
            manager,
        } = &mut *self.inner;
        let manager = manager.as_mut().ok_or_else(|| {
            EngineError::KvPaging("KV page manager is no longer available".to_string())
        })?;
        let mut io = GpuPageIo {
            device,
            queue,
            pages: &paged.pages,
            table: &paged.table,
            ring,
            readback,
            readback_pages: *readback_pages,
            page_bytes: *page_bytes as usize,
            pool_pages: *pool_pages,
            logical_pages: *logical_pages,
        };
        f(manager, &mut io)
    }

    pub fn ensure_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        layer: u32,
        last_pos: usize,
    ) -> Result<(), EngineError> {
        let result = self.with_io(device, queue, |manager, io| {
            manager.ensure_layer(io, slot, layer, last_pos)
        });
        self.publish();
        result
    }

    pub fn mark_dirty_range(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        layer: u32,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), EngineError> {
        let result = self.with_io(device, queue, |manager, io| {
            manager.mark_dirty_range(io, slot, layer, start_pos, end_pos)
        });
        self.publish();
        result
    }

    pub fn validate_snapshot_rows(
        &mut self,
        slot: u32,
        rows: usize,
    ) -> Result<SnapshotRowsPlan, EngineError> {
        let result = match self.inner.manager.as_ref() {
            Some(manager) => manager.validate_snapshot_rows(slot, rows),
            None => Err(EngineError::KvPaging(
                "KV page manager is no longer available".to_string(),
            )),
        };
        self.publish();
        result
    }

    pub fn snapshot_layer_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        rows: usize,
        layer: u32,
    ) -> Result<Vec<AlignedBuffer>, EngineError> {
        let result = self.with_io(device, queue, |manager, io| {
            manager.snapshot_layer_buffers(io, slot, rows, layer)
        });
        self.publish();
        result
    }

    pub fn validate_restore_rows(
        &mut self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<RestoreRowsPlan, EngineError> {
        let result = match self.inner.manager.as_ref() {
            Some(manager) => manager.validate_restore_rows(slot, rows, payload),
            None => Err(EngineError::KvPaging(
                "KV page manager is no longer available".to_string(),
            )),
        };
        self.publish();
        result
    }

    pub fn begin_restore(&mut self, slot: u32) -> Result<(), EngineError> {
        let result = match self.inner.manager.as_mut() {
            Some(manager) => manager.begin_restore(slot),
            None => Err(EngineError::KvPaging(
                "KV page manager is no longer available".to_string(),
            )),
        };
        self.publish();
        result
    }

    pub fn write_restore_layer(
        &mut self,
        slot: u32,
        layer: u32,
        rows: usize,
        bufs: &mut [AlignedBuffer],
    ) -> Result<(), EngineError> {
        let result = match self.inner.manager.as_mut() {
            Some(manager) => manager.write_restore_layer(slot, layer, rows, bufs),
            None => Err(EngineError::KvPaging(
                "KV page manager is no longer available".to_string(),
            )),
        };
        self.publish();
        result
    }

    pub fn finish_restore(&mut self, slot: u32, rows: usize) -> Result<(), EngineError> {
        let result = match self.inner.manager.as_mut() {
            Some(manager) => manager.finish_restore(slot, rows),
            None => Err(EngineError::KvPaging(
                "KV page manager is no longer available".to_string(),
            )),
        };
        self.publish();
        result
    }

    pub fn abort_restore(&mut self, slot: u32) {
        if let Some(manager) = self.inner.manager.as_mut() {
            manager.abort_restore(slot);
        }
        self.publish();
    }

    pub fn note_streamed_submit(&mut self) {
        if let Some(manager) = self.inner.manager.as_mut() {
            manager.note_streamed_submit();
        }
        self.publish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_param_structs_are_64_bytes() {
        assert_eq!(std::mem::size_of::<PagedAttnParams>(), 64);
        assert_eq!(std::mem::size_of::<PagedStoreParams>(), 64);
        assert_eq!(std::mem::size_of::<PagedKvStoreParams>(), 64);
    }

    fn plan_cfg(n_head_kv: usize, key_len: usize, value_len: usize, n_layer: usize) -> ModelConfig {
        use crate::config::RopeScaling;
        ModelConfig {
            arch: "llama".to_string(),
            name: "tiny".to_string(),
            n_vocab: 64,
            n_embd: 64,
            n_layer,
            n_ff: 128,
            n_head: 2,
            n_head_kv,
            key_len,
            value_len,
            rms_eps: 1e-5,
            context_length: 8192,
            rope_freq_base: 10000.0,
            rope_dim: 32,
            rope_adjacent_pairs: false,
            rope_scaling: RopeScaling::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_expert: 0,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: None,
        }
    }

    fn plan_req(
        pool_mib: Option<u64>,
        page_kib: Option<u32>,
        pool_pages: Option<u32>,
    ) -> KvPagingRequest {
        KvPagingRequest {
            dir: PathBuf::from("unused"),
            pool_mib,
            page_kib,
            pool_pages,
        }
    }

    #[test]
    fn plan_pool_math_clamping_and_limits() {
        let cfg = plan_cfg(2, 64, 64, 24); // Qwen2.5-like geometry
        let big = PagedLimits {
            max_buffer_size: 4 * 1024 * 1024 * 1024,
            max_binding_size: 4 * 1024 * 1024 * 1024,
        };

        // Qwen2.5 f16 ctx 512: P=128, page=64 KiB, pages/layer=4.
        let plan = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            512,
            24,
            6,
            &plan_req(Some(1), None, None),
            big,
        )
        .unwrap();
        assert_eq!(plan.layout.page_bytes, 64 * 1024);
        assert_eq!(plan.pages_per_layer, 4);
        assert_eq!(plan.logical_pages, 6 * 24 * 4);
        assert_eq!(plan.pool_pages, 16); // floor(1 MiB / 64 KiB)
        assert_eq!(plan.pool_bytes, 1024 * 1024);
        assert_eq!(plan.staging_slots, 16);
        assert_eq!(plan.readback_pages, 16);
        assert_eq!(plan.aux_bytes(), 2 * 1024 * 1024);

        // Requested pool larger than logical clamps to logical_pages.
        let plan = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            512,
            24,
            1,
            &plan_req(Some(16), None, None),
            big,
        )
        .unwrap();
        assert_eq!(plan.logical_pages, 96);
        assert_eq!(plan.pool_pages, 96);
        assert_eq!(plan.pool_bytes, 6 * 1024 * 1024);

        // Multi-slot `--kv-pool-mib` equal to one layer's pages:
        // ctx 8192 -> 64 pages/layer; 4 MiB = 64 pages of 64 KiB.
        let plan = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            8192,
            24,
            2,
            &plan_req(Some(4), None, None),
            big,
        )
        .unwrap();
        assert_eq!(plan.pages_per_layer, 64);
        assert_eq!(plan.logical_pages, 2 * 24 * 64);
        assert_eq!(plan.pool_pages, 64);
        assert_eq!(plan.pool_pages, plan.pages_per_layer);

        // int8 floor division: 128 KiB target on Qwen2.5 yields 68 KiB pages
        // (P=256), so a 1 MiB pool holds floor(1048576/69632) = 15 pages.
        let plan = plan_paged_kv(
            &cfg,
            KvCacheType::Int8,
            512,
            24,
            6,
            &plan_req(Some(1), Some(128), None),
            big,
        )
        .unwrap();
        assert_eq!(plan.layout.page_bytes, 68 * 1024);
        assert_eq!(plan.pages_per_layer, 2);
        assert_eq!(plan.logical_pages, 6 * 24 * 2);
        assert_eq!(plan.pool_pages, 15);
        assert_eq!(plan.staging_slots, 15);
        assert_eq!(plan.readback_pages, 15);

        // Exact pool override must still be >= pages_per_layer.
        let err = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            512,
            24,
            6,
            &plan_req(None, None, Some(3)),
            big,
        )
        .unwrap_err();
        assert!(err.contains("pages_per_layer=4"), "{err}");

        // Qwen3-0.6B int8 ctx 512: P=16, 36 KiB pages, pages_per_layer=32;
        // a 1 MiB pool holds only 28 pages and is rejected with guidance.
        let qwen3 = plan_cfg(8, 128, 128, 28);
        let err = plan_paged_kv(
            &qwen3,
            KvCacheType::Int8,
            512,
            28,
            1,
            &plan_req(Some(1), None, None),
            big,
        )
        .unwrap_err();
        assert!(err.contains("pages_per_layer=32"), "{err}");
        assert!(err.contains("raise --kv-pool-mib"), "{err}");

        // Pool binding limit rejection.
        let small_binding = PagedLimits {
            max_buffer_size: 4 * 1024 * 1024 * 1024,
            max_binding_size: 8 * 1024 * 1024,
        };
        let err = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            512,
            24,
            6,
            &plan_req(Some(16), None, None),
            small_binding,
        )
        .unwrap_err();
        assert!(err.contains("above the GPU buffer limit"), "{err}");

        // Page-table limit rejection (pool fits, table exceeds max buffer).
        let table_limits = PagedLimits {
            max_buffer_size: 4 * 1024 * 1024,
            max_binding_size: 4 * 1024 * 1024,
        };
        let err = plan_paged_kv(
            &cfg,
            KvCacheType::F16,
            8192,
            24,
            3000, // logical = 4,608,000 pages -> table 18,432,000 B
            &plan_req(None, None, Some(64)),
            table_limits,
        )
        .unwrap_err();
        assert!(err.contains("page table needs"), "{err}");
    }

    #[test]
    fn plan_large_page_staging_budget() {
        let qwen3 = plan_cfg(8, 128, 128, 28);
        let limits = PagedLimits {
            max_buffer_size: 64 * 1024 * 1024,
            max_binding_size: 64 * 1024 * 1024,
        };
        let plan = plan_paged_kv(
            &qwen3,
            KvCacheType::F16,
            8192,
            28,
            1,
            &plan_req(Some(32), Some(MAX_PAGE_KIB), None),
            limits,
        )
        .unwrap();
        assert_eq!(plan.layout.page_bytes, 16 * 1024 * 1024);
        assert_eq!(plan.layout.positions_per_page, 4096);
        assert_eq!(plan.pages_per_layer, 2);
        assert_eq!(plan.logical_pages, 56);
        assert_eq!(plan.pool_pages, 2);
        assert_eq!(plan.staging_slots, 1);
        assert_eq!(plan.readback_pages, 1);
        assert_eq!(plan.readback_bytes, 16 * 1024 * 1024);
        assert_eq!(plan.aux_bytes(), 32 * 1024 * 1024);

        // A 16 MiB page cannot fit a smaller max buffer.
        let tiny = PagedLimits {
            max_buffer_size: 8 * 1024 * 1024,
            max_binding_size: 8 * 1024 * 1024,
        };
        let err = plan_paged_kv(
            &qwen3,
            KvCacheType::F16,
            8192,
            28,
            1,
            &plan_req(Some(32), Some(MAX_PAGE_KIB), None),
            tiny,
        )
        .unwrap_err();
        assert!(err.contains("page size"), "{err}");
        assert!(err.contains("above the GPU buffer limit"), "{err}");
        assert!(err.contains("--kv-page-kib"), "{err}");
    }
}
