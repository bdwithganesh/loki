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
    KvPagingRequest, KvPagingStats, DEFAULT_PAGE_KIB, MAX_PAGE_KIB, MIN_PAGE_KIB,
};
use crate::page_cache::StagingRing;
use crate::EngineError;

use super::make_pipeline;

const STAGING_SLOTS: usize = 16;
const READBACK_MAX_PAGES: u32 = 16;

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
    pub gpu_layers: u32,
    pub pages_per_layer: u32,
    pub pool_pages: u32,
    pub dir: PathBuf,
    pub data_path: PathBuf,
    pub meta_path: PathBuf,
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
            {
                let data = self.readback.slice(..bytes as u64).get_mapped_range();
                for (i, dst_buf) in dst[base_idx..base_idx + chunk.len()].iter_mut().enumerate() {
                    let off = i * self.page_bytes;
                    dst_buf.as_mut_slice()[..self.page_bytes]
                        .copy_from_slice(&data[off..off + self.page_bytes]);
                }
            }
            self.readback.unmap();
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
        if gpu_layers == 0 || slots == 0 {
            return Err("KV paging requires at least one GPU layer and one slot".to_string());
        }
        let capacity_u32 = u32::try_from(capacity)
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
        let limits = device.limits();
        let pool_bytes = u64::from(effective_pool_pages) * page_bytes;
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size as u64;
        if pool_bytes > max_buffer || pool_bytes > max_binding {
            return Err(format!(
                "KV paging: pool of {effective_pool_pages} pages needs {} MiB, above the GPU buffer limit; lower --kv-pool-mib",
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
        if table_bytes == 0 || table_bytes > max_buffer || table_bytes > max_binding {
            return Err(format!(
                "KV paging: page table needs {} bytes, above GPU buffer limits",
                table_bytes
            ));
        }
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
        let ring = StagingRing::new(device, layout.page_bytes as usize, STAGING_SLOTS)
            .map_err(|e| format!("KV paging: staging ring creation failed: {e}"))?;
        let readback_pages = READBACK_MAX_PAGES
            .min(effective_pool_pages.max(1))
            .min(
                (max_buffer / page_bytes.max(1))
                    .max(1)
                    .min(u64::from(u32::MAX)) as u32,
            )
            .max(1);
        let readback_bytes = u64::from(readback_pages) * page_bytes;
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
            gpu_layers,
            pages_per_layer,
            pool_pages: effective_pool_pages,
            dir: req.dir.clone(),
            data_path,
            meta_path,
        })
    }

    pub fn table_base(&self, slot: u32, layer: u32) -> u32 {
        self.layout
            .table_base(slot, layer, self.pages_per_layer, self.gpu_layers)
    }

    pub fn stats(&self) -> KvPagingStats {
        let guard = self.io.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .manager
            .as_ref()
            .map(|m| m.stats())
            .unwrap_or_default()
    }

    pub fn lock(&self) -> PagedLock<'_> {
        PagedLock {
            paged: self,
            inner: self.io.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }
}

impl Drop for PagedKv {
    fn drop(&mut self) {
        {
            let mut guard = self.io.lock().unwrap_or_else(|e| e.into_inner());
            // Dropping the manager closes the IoLink workers and the container
            // file handles before the files are removed below.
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

impl PagedLock<'_> {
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
        self.with_io(device, queue, |manager, io| {
            manager.ensure_layer(io, slot, layer, last_pos)
        })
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
        self.with_io(device, queue, |manager, io| {
            manager.mark_dirty_range(io, slot, layer, start_pos, end_pos)
        })
    }

    pub fn snapshot_rows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: u32,
        rows: usize,
    ) -> Result<Vec<u8>, EngineError> {
        self.with_io(device, queue, |manager, io| {
            manager.snapshot_rows(io, slot, rows)
        })
    }

    pub fn restore_rows(
        &mut self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        let manager = self.inner.manager.as_mut().ok_or_else(|| {
            EngineError::KvPaging("KV page manager is no longer available".to_string())
        })?;
        manager.restore_rows(slot, rows, payload)
    }

    pub fn note_streamed_submit(&mut self) {
        if let Some(manager) = self.inner.manager.as_mut() {
            manager.note_streamed_submit();
        }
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
}
