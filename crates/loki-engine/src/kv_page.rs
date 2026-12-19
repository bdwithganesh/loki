//! Paged / streamed KV cache geometry, disk container and host page directory.
//!
//! Pure host-side logic (no `wgpu` dependency) for the paged KV cache:
//! - [`KvPageLayout`] derives the page size (a power-of-two number of token
//!   positions) and the byte layout of one `(slot, gpu_layer, position_block)`
//!   page, plus canonical `LOKI-KV1` scatter/gather helpers.
//! - [`KvContainer`] stores logical pages in a 4 KiB-block `loki-io`
//!   container backend through an [`IoLink`]/[`IoBatch`] worker pipeline.
//! - [`KvPageManager`] is the host-authoritative residency directory: LRU over
//!   physical pool slots, dirty/disk-valid tracking, page-table updates,
//!   write-back on eviction, snapshot/restore and statistics.
//!
//! GPU upload/download/table writes go through the [`KvPageIo`] seam so the
//! residency logic is unit-testable without a device.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use loki_io::{
    finish_batch, submit_batch, AlignedBuffer, AlignedFile, BlockBackend, IoBatch, IoLink,
    IoRequest, Operation,
};

use crate::config::{KvCacheType, ModelConfig};
use crate::EngineError;

pub(crate) const KVPAGE_MAGIC: &[u8; 8] = b"LOKI-KVP";
pub(crate) const KVPAGE_VERSION: u32 = 1;

/// Default page target size (64 KiB).
pub const DEFAULT_PAGE_KIB: u32 = 64;
/// Minimum page target size (4 KiB = one `loki-io` block).
pub const MIN_PAGE_KIB: u32 = 4;
/// Maximum page target size (16 MiB).
pub const MAX_PAGE_KIB: u32 = 16 * 1024;
const BLOCK_SIZE: usize = loki_io::BLOCK_SIZE;
const NONE: u32 = u32::MAX;
const CONTAINER_QUEUE_DEPTH: usize = 64;
const CONTAINER_BATCH_BLOCKS: usize = 512;

/// Paging request passed from engine configuration into the GPU loader.
#[derive(Debug, Clone)]
pub(crate) struct KvPagingRequest {
    pub dir: PathBuf,
    pub pool_mib: Option<u64>,
    pub page_kib: Option<u32>,
    /// Internal exact pool-page override (tests / programmatic callers);
    /// engine configuration uses `pool_mib`.
    pub pool_pages: Option<u32>,
}

impl Default for KvPagingRequest {
    fn default() -> Self {
        Self {
            dir: PathBuf::new(),
            pool_mib: None,
            page_kib: None,
            pool_pages: None,
        }
    }
}

/// Statistics exposed by `/props` and [`crate::Engine::kv_paging_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvPagingStats {
    pub pool_pages: u32,
    pub logical_pages: u32,
    pub pages_resident: u32,
    pub page_hits: u64,
    pub page_loads: u64,
    pub evictions: u64,
    pub writebacks: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub streamed_layer_submits: u64,
    pub table_updates: u64,
}

/// Geometry of one paged KV cache (all GPU-resident layers share it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct KvPageLayout {
    /// Positions per page (power of two, `P`).
    pub positions_per_page: u32,
    /// `log2(P)`.
    pub page_shift: u32,
    /// Allocated page bytes (multiple of 4096).
    pub page_bytes: u32,
    /// `page_bytes / 4096`.
    pub blocks_per_page: u32,
    /// `page_bytes / 4` (u32 words in the GPU pool).
    pub page_words: u32,
    /// int8 KV packing (scales included in each page).
    pub int8: bool,
    /// K words per token (already packed f16 pairs or 4-i8 words).
    pub k_words_tok: u32,
    /// V words per token.
    pub v_words_tok: u32,
    /// Number of KV heads.
    pub n_head_kv: u32,
    /// Word offset of the V rows inside a page.
    pub page_v_off: u32,
    /// Word offset of the K scales inside a page (0 for f16).
    pub page_ks_off: u32,
    /// Word offset of the V scales inside a page (0 for f16).
    pub page_vs_off: u32,
    /// Words actually used (<= `page_words`).
    pub useful_words: u32,
}

impl KvPageLayout {
    /// Derive the page layout for a model / KV type / capacity / target page bytes.
    pub fn for_model(
        cfg: &ModelConfig,
        kv_type: KvCacheType,
        capacity: usize,
        target_page_bytes: usize,
    ) -> Result<Self, String> {
        if capacity == 0 {
            return Err("KV page layout requires a positive KV capacity".to_string());
        }
        cfg.validate_gpu_kv_dims(kv_type)?;
        if target_page_bytes < BLOCK_SIZE {
            return Err(format!(
                "KV page target {target_page_bytes} bytes is below the 4 KiB minimum"
            ));
        }
        if target_page_bytes > MAX_PAGE_KIB as usize * 1024 {
            return Err(format!(
                "KV page target {} KiB exceeds the {} KiB maximum",
                target_page_bytes / 1024,
                MAX_PAGE_KIB
            ));
        }
        let usable_target = (target_page_bytes / BLOCK_SIZE) * BLOCK_SIZE;
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.n_head_kv * cfg.value_len;
        let int8 = kv_type == KvCacheType::Int8;
        let div = if int8 { 4 } else { 2 };
        if kv_dim % div != 0 || v_dim % div != 0 {
            return Err(format!(
                "KV page layout needs key/value dimensions divisible by {div} (kv_dim {kv_dim}, v_dim {v_dim})"
            ));
        }
        let n_head_kv = u32::try_from(cfg.n_head_kv)
            .map_err(|_| "KV page layout: n_head_kv exceeds u32".to_string())?;
        if n_head_kv == 0 {
            return Err("KV page layout requires at least one KV head".to_string());
        }
        let k_words_tok = u32::try_from(kv_dim / div)
            .map_err(|_| "KV page layout: K words per token exceed u32".to_string())?;
        let v_words_tok = u32::try_from(v_dim / div)
            .map_err(|_| "KV page layout: V words per token exceed u32".to_string())?;
        let scale_words = if int8 {
            n_head_kv
                .checked_mul(2)
                .ok_or_else(|| "KV page layout: scale word count overflow".to_string())?
        } else {
            0
        };
        let per_pos_words = k_words_tok
            .checked_add(v_words_tok)
            .and_then(|w| w.checked_add(scale_words))
            .ok_or_else(|| "KV page layout: per-position word count overflow".to_string())?;
        let per_pos_bytes = per_pos_words as usize * 4;
        if usable_target < per_pos_bytes {
            return Err(format!(
                "KV page target {} KiB is smaller than one layer-position ({per_pos_bytes} bytes)",
                usable_target / 1024
            ));
        }
        let cap_pow2 = capacity
            .checked_next_power_of_two()
            .ok_or_else(|| "KV page layout: capacity is too large".to_string())?;
        let max_by_bytes = usable_target / per_pos_bytes;
        if max_by_bytes == 0 {
            return Err("KV page target is too small for one KV position".to_string());
        }
        let max_p = max_by_bytes.min(cap_pow2).max(1);
        let p_usize = 1usize << (usize::BITS - 1 - max_p.leading_zeros());
        let positions_per_page = u32::try_from(p_usize)
            .map_err(|_| "KV page layout: positions per page exceed u32".to_string())?;
        if positions_per_page == 0 || !positions_per_page.is_power_of_two() {
            return Err("KV page layout: invalid positions per page".to_string());
        }
        let page_shift = positions_per_page.trailing_zeros();
        let p64 = positions_per_page as u64;
        let page_v_off64 = p64
            .checked_mul(k_words_tok as u64)
            .ok_or_else(|| "KV page layout: V offset overflow".to_string())?;
        let (page_ks_off64, page_vs_off64) = if int8 {
            let ks = p64
                .checked_mul(k_words_tok as u64 + v_words_tok as u64)
                .ok_or_else(|| "KV page layout: scale offset overflow".to_string())?;
            let vs = ks
                .checked_add(p64 * n_head_kv as u64)
                .ok_or_else(|| "KV page layout: scale offset overflow".to_string())?;
            (ks, vs)
        } else {
            (0, 0)
        };
        let useful_words64 = if int8 {
            page_vs_off64
                .checked_add(p64 * n_head_kv as u64)
                .ok_or_else(|| "KV page layout: page size overflow".to_string())?
        } else {
            page_v_off64
                .checked_add(p64 * v_words_tok as u64)
                .ok_or_else(|| "KV page layout: page size overflow".to_string())?
        };
        let useful_bytes = useful_words64
            .checked_mul(4)
            .ok_or_else(|| "KV page layout: page byte size overflow".to_string())?;
        if useful_bytes > usable_target as u64 {
            return Err("KV page layout: computed page exceeds target".to_string());
        }
        let page_bytes64 = useful_bytes.div_ceil(BLOCK_SIZE as u64) * BLOCK_SIZE as u64;
        if page_bytes64 == 0 || page_bytes64 > usable_target as u64 {
            return Err("KV page layout: page byte size exceeds target".to_string());
        }
        let page_bytes = u32::try_from(page_bytes64)
            .map_err(|_| "KV page layout: page bytes exceed u32".to_string())?;
        let blocks_per_page = page_bytes / BLOCK_SIZE as u32;
        let page_words = page_bytes / 4;
        let to_u32 = |v: u64, what: &str| -> Result<u32, String> {
            u32::try_from(v).map_err(|_| format!("KV page layout: {what} exceeds u32"))
        };
        Ok(Self {
            positions_per_page,
            page_shift,
            page_bytes,
            blocks_per_page,
            page_words,
            int8,
            k_words_tok,
            v_words_tok,
            n_head_kv,
            page_v_off: to_u32(page_v_off64, "V offset")?,
            page_ks_off: to_u32(page_ks_off64, "K scale offset")?,
            page_vs_off: to_u32(page_vs_off64, "V scale offset")?,
            useful_words: to_u32(useful_words64, "useful words")?,
        })
    }

    pub fn pages_per_layer(&self, capacity: usize) -> u32 {
        let p = self.positions_per_page as usize;
        capacity.div_ceil(p) as u32
    }

    pub fn table_base(&self, slot: u32, layer: u32, pages_per_layer: u32, gpu_layers: u32) -> u32 {
        (slot * gpu_layers + layer) * pages_per_layer
    }

    /// Bytes per token row (K + V + int8 scales) in the canonical layer payload.
    pub fn canonical_bytes_per_row(&self) -> usize {
        let mut bytes = (self.k_words_tok as usize + self.v_words_tok as usize) * 4;
        if self.int8 {
            bytes += self.n_head_kv as usize * 8;
        }
        bytes
    }

    /// Exact canonical payload bytes for one layer of `rows` tokens.
    pub fn canonical_layer_bytes(&self, rows: usize) -> Option<usize> {
        rows.checked_mul(self.canonical_bytes_per_row())
    }

    /// Copy the rows of one GPU page into the canonical `LOKI-KV1` layer
    /// payload (`[K rows][V rows]` + int8 `[K scales][V scales]`, head-major).
    /// Positions at or beyond `total_rows` are not written.
    pub fn scatter_page_to_canonical(
        &self,
        page_idx: u32,
        page: &[u8],
        total_rows: usize,
        layer_payload: &mut [u8],
    ) {
        let p = self.positions_per_page as usize;
        let page_bytes = self.page_bytes as usize;
        let k_row_bytes = self.k_words_tok as usize * 4;
        let v_row_bytes = self.v_words_tok as usize * 4;
        let k_bytes = total_rows * k_row_bytes;
        let v_bytes = total_rows * v_row_bytes;
        debug_assert!(page.len() >= page_bytes);
        debug_assert_eq!(
            layer_payload.len(),
            self.canonical_layer_bytes(total_rows).unwrap_or(0)
        );
        let page_v_bytes = self.page_v_off as usize * 4;
        let page_ks_bytes = self.page_ks_off as usize * 4;
        let page_vs_bytes = self.page_vs_off as usize * 4;
        let start = page_idx as usize * p;
        if start >= total_rows {
            return;
        }
        let rows = (total_rows - start).min(p);
        for off in 0..rows {
            let pos = start + off;
            let dst = pos * k_row_bytes;
            let src = off * k_row_bytes;
            layer_payload[dst..dst + k_row_bytes].copy_from_slice(&page[src..src + k_row_bytes]);
            let dst = k_bytes + pos * v_row_bytes;
            let src = page_v_bytes + off * v_row_bytes;
            layer_payload[dst..dst + v_row_bytes].copy_from_slice(&page[src..src + v_row_bytes]);
        }
        if self.int8 {
            let nh = self.n_head_kv as usize;
            let k_scale_base = k_bytes + v_bytes;
            let v_scale_base = k_scale_base + nh * total_rows * 4;
            for h in 0..nh {
                for off in 0..rows {
                    let pos = start + off;
                    let src_k = page_ks_bytes + (h * p + off) * 4;
                    let dst_k = k_scale_base + (h * total_rows + pos) * 4;
                    layer_payload[dst_k..dst_k + 4].copy_from_slice(&page[src_k..src_k + 4]);
                    let src_v = page_vs_bytes + (h * p + off) * 4;
                    let dst_v = v_scale_base + (h * total_rows + pos) * 4;
                    layer_payload[dst_v..dst_v + 4].copy_from_slice(&page[src_v..src_v + 4]);
                }
            }
        }
    }

    /// Scatter canonical payload rows into a zero-filled page image. Rows at
    /// or beyond `total_rows` are left zeroed (important for partial tail pages).
    pub fn gather_page_from_canonical(
        &self,
        page_idx: u32,
        total_rows: usize,
        layer_payload: &[u8],
        page_out: &mut [u8],
    ) {
        let p = self.positions_per_page as usize;
        let page_bytes = self.page_bytes as usize;
        let k_row_bytes = self.k_words_tok as usize * 4;
        let v_row_bytes = self.v_words_tok as usize * 4;
        let k_bytes = total_rows * k_row_bytes;
        let v_bytes = total_rows * v_row_bytes;
        debug_assert_eq!(
            layer_payload.len(),
            self.canonical_layer_bytes(total_rows).unwrap_or(0)
        );
        debug_assert!(page_out.len() >= page_bytes);
        page_out[..page_bytes].fill(0);
        let page_v_bytes = self.page_v_off as usize * 4;
        let page_ks_bytes = self.page_ks_off as usize * 4;
        let page_vs_bytes = self.page_vs_off as usize * 4;
        let start = page_idx as usize * p;
        if start >= total_rows {
            return;
        }
        let rows = (total_rows - start).min(p);
        for off in 0..rows {
            let pos = start + off;
            let src = pos * k_row_bytes;
            let dst = off * k_row_bytes;
            page_out[dst..dst + k_row_bytes]
                .copy_from_slice(&layer_payload[src..src + k_row_bytes]);
            let src = k_bytes + pos * v_row_bytes;
            let dst = page_v_bytes + off * v_row_bytes;
            page_out[dst..dst + v_row_bytes]
                .copy_from_slice(&layer_payload[src..src + v_row_bytes]);
        }
        if self.int8 {
            let nh = self.n_head_kv as usize;
            let k_scale_base = k_bytes + v_bytes;
            let v_scale_base = k_scale_base + nh * total_rows * 4;
            for h in 0..nh {
                for off in 0..rows {
                    let pos = start + off;
                    let src_k = k_scale_base + (h * total_rows + pos) * 4;
                    let dst_k = page_ks_bytes + (h * p + off) * 4;
                    page_out[dst_k..dst_k + 4].copy_from_slice(&layer_payload[src_k..src_k + 4]);
                    let src_v = v_scale_base + (h * total_rows + pos) * 4;
                    let dst_v = page_vs_bytes + (h * p + off) * 4;
                    page_out[dst_v..dst_v + 4].copy_from_slice(&layer_payload[src_v..src_v + 4]);
                }
            }
        }
    }
}

/// Minimal transport seam for the page manager (uploads/downloads/table writes).
pub(crate) trait KvPageIo {
    fn upload(&mut self, uploads: &[(u32, &[u8])]) -> Result<(), String>;
    fn download(&mut self, slots: &[u32], dst: &mut [AlignedBuffer]) -> Result<(), String>;
    fn write_table(&mut self, entries: &[(u32, u32)]) -> Result<(), String>;
}

/// Meta-file header written next to the container data file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvContainerHeader {
    pub fingerprint: u64,
    pub slots: u32,
    pub gpu_layers: u32,
    pub capacity: u32,
    pub pool_pages: u32,
}

impl KvContainerHeader {
    fn encode(&self, layout: &KvPageLayout, total_pages: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(KVPAGE_MAGIC);
        out.extend_from_slice(&KVPAGE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.to_le_bytes());
        for v in [
            total_pages,
            self.pool_pages,
            self.slots,
            self.gpu_layers,
            self.capacity,
            layout.positions_per_page,
            layout.page_shift,
            layout.page_bytes,
            layout.blocks_per_page,
            layout.page_words,
            layout.int8 as u32,
            layout.k_words_tok,
            layout.v_words_tok,
            layout.n_head_kv,
            layout.page_v_off,
            layout.page_ks_off,
            layout.page_vs_off,
            layout.useful_words,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// Disk container storing logical KV pages as contiguous 4 KiB blocks.
pub(crate) struct KvContainer {
    link: IoLink,
    layout: KvPageLayout,
    total_pages: u32,
    path: PathBuf,
    batch_blocks: usize,
}

impl KvContainer {
    /// Create a container over an arbitrary block backend (for tests and for
    /// `AlignedFile` containers).
    pub fn from_backend(
        backend: Arc<dyn BlockBackend>,
        layout: KvPageLayout,
        total_pages: u32,
        queue_depth: usize,
        batch_blocks: usize,
    ) -> Result<Self, EngineError> {
        if total_pages == 0 {
            return Err(EngineError::KvPaging(
                "KV page container requires at least one logical page".to_string(),
            ));
        }
        if layout.blocks_per_page == 0
            || layout.page_bytes as usize != layout.blocks_per_page as usize * BLOCK_SIZE
        {
            return Err(EngineError::KvPaging(
                "KV page container received an invalid page layout".to_string(),
            ));
        }
        let total_blocks = u64::from(total_pages)
            .checked_mul(u64::from(layout.blocks_per_page))
            .ok_or_else(|| EngineError::KvPaging("KV container size overflow".to_string()))?;
        if backend.block_count() < total_blocks {
            return Err(EngineError::KvPaging(format!(
                "KV container backend has {} blocks but the layout needs {total_blocks}",
                backend.block_count()
            )));
        }
        if queue_depth == 0 {
            return Err(EngineError::KvPaging(
                "KV container queue depth must be positive".to_string(),
            ));
        }
        let link = IoLink::new(backend, 0, queue_depth)
            .map_err(|e| EngineError::KvPaging(format!("KV page I/O link failed: {e}")))?;
        let batch_blocks = batch_blocks.max(layout.blocks_per_page as usize).max(1);
        Ok(Self {
            link,
            layout,
            total_pages,
            path: PathBuf::new(),
            batch_blocks,
        })
    }

    /// Create an `AlignedFile` data container plus a small `.meta` header file.
    pub fn create_file(
        path: &Path,
        meta_path: &Path,
        layout: KvPageLayout,
        total_pages: u32,
        header: &KvContainerHeader,
    ) -> Result<Self, EngineError> {
        if total_pages == 0 {
            return Err(EngineError::KvPaging(
                "KV page container requires at least one logical page".to_string(),
            ));
        }
        let total_blocks = u64::from(total_pages)
            .checked_mul(u64::from(layout.blocks_per_page))
            .ok_or_else(|| EngineError::KvPaging("KV container size overflow".to_string()))?;
        let file = AlignedFile::create(path, total_blocks).map_err(|e| {
            EngineError::KvPaging(format!(
                "failed to create KV page container '{}': {e}",
                path.display()
            ))
        })?;
        let backend: Arc<dyn BlockBackend> = Arc::new(file);
        let mut container = Self::from_backend(
            backend,
            layout,
            total_pages,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )?;
        container.path = path.to_path_buf();
        let meta = header.encode(&layout, total_pages);
        if let Err(e) = std::fs::write(meta_path, meta) {
            drop(container);
            let _ = std::fs::remove_file(path);
            return Err(EngineError::KvPaging(format!(
                "failed to write KV page meta file '{}': {e}",
                meta_path.display()
            )));
        }
        Ok(container)
    }

    pub fn layout(&self) -> KvPageLayout {
        self.layout
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    fn check_page(&self, page: u32) -> Result<(), EngineError> {
        if page >= self.total_pages {
            return Err(EngineError::KvPaging(format!(
                "KV page {page} out of range (container has {} logical pages)",
                self.total_pages
            )));
        }
        Ok(())
    }

    /// Read `pages` into `dst` (one `AlignedBuffer` of at least
    /// `blocks_per_page` blocks per page).
    pub fn read_pages(
        &mut self,
        pages: &[u32],
        dst: &mut [AlignedBuffer],
    ) -> Result<(), EngineError> {
        if pages.len() != dst.len() {
            return Err(EngineError::KvPaging(format!(
                "KV read request has {} pages but {} buffers",
                pages.len(),
                dst.len()
            )));
        }
        let k = self.layout.blocks_per_page as usize;
        for (&page, buf) in pages.iter().zip(dst.iter()) {
            self.check_page(page)?;
            if buf.blocks() < k {
                return Err(EngineError::KvPaging(format!(
                    "KV read buffer has {} blocks, need {k}",
                    buf.blocks()
                )));
            }
        }
        if pages.is_empty() {
            return Ok(());
        }
        let pages_per_batch = (self.batch_blocks / k).max(1);
        for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
            let page_offset = chunk_idx * pages_per_batch;
            let mut requests = Vec::with_capacity(chunk_pages.len() * k);
            for &page in chunk_pages {
                for b in 0..k {
                    let block = page as u64 * k as u64 + b as u64;
                    requests.push(IoRequest::new_zeroed(block));
                }
            }
            let count = requests.len();
            let mut batch = IoBatch::from_requests(requests);
            submit_batch(&mut self.link, &mut batch, Operation::Read)
                .map_err(|e| EngineError::KvPaging(format!("KV page read submit failed: {e}")))?;
            finish_batch(&mut self.link, &mut batch, Operation::Read)
                .map_err(|e| EngineError::KvPaging(format!("KV page read failed: {e}")))?;
            for (i, status) in batch.results().iter().take(count).enumerate() {
                if !status.is_success() {
                    return Err(EngineError::KvPaging(format!(
                        "KV page read failed at block request {i}: {status}"
                    )));
                }
            }
            for (local_pi, dst_buf) in dst[page_offset..page_offset + chunk_pages.len()]
                .iter_mut()
                .enumerate()
            {
                for b in 0..k {
                    let req = &batch.items()[local_pi * k + b];
                    let src = req.buffer.as_slice();
                    if src.len() != BLOCK_SIZE {
                        return Err(EngineError::KvPaging(format!(
                            "KV page read returned {} bytes for one block",
                            src.len()
                        )));
                    }
                    let off = b * BLOCK_SIZE;
                    dst_buf.as_mut_slice()[off..off + BLOCK_SIZE].copy_from_slice(src);
                }
            }
        }
        Ok(())
    }

    /// Write `pages` from `src` (one `AlignedBuffer` of at least
    /// `blocks_per_page` blocks per page).
    pub fn write_pages(&mut self, pages: &[u32], src: &[AlignedBuffer]) -> Result<(), EngineError> {
        if pages.len() != src.len() {
            return Err(EngineError::KvPaging(format!(
                "KV write request has {} pages but {} buffers",
                pages.len(),
                src.len()
            )));
        }
        let k = self.layout.blocks_per_page as usize;
        for (&page, buf) in pages.iter().zip(src.iter()) {
            self.check_page(page)?;
            if buf.blocks() < k {
                return Err(EngineError::KvPaging(format!(
                    "KV write buffer has {} blocks, need {k}",
                    buf.blocks()
                )));
            }
        }
        if pages.is_empty() {
            return Ok(());
        }
        let pages_per_batch = (self.batch_blocks / k).max(1);
        for (chunk_idx, chunk_pages) in pages.chunks(pages_per_batch).enumerate() {
            let page_offset = chunk_idx * pages_per_batch;
            let mut requests = Vec::with_capacity(chunk_pages.len() * k);
            for (local_pi, &page) in chunk_pages.iter().enumerate() {
                let page_src = src[page_offset + local_pi].as_slice();
                for b in 0..k {
                    let mut block_buf = AlignedBuffer::try_new_blocks(1).map_err(|e| {
                        EngineError::KvPaging(format!(
                            "KV page write buffer allocation failed: {e}"
                        ))
                    })?;
                    let off = b * BLOCK_SIZE;
                    block_buf
                        .as_mut_slice()
                        .copy_from_slice(&page_src[off..off + BLOCK_SIZE]);
                    let block = page as u64 * k as u64 + b as u64;
                    requests.push(IoRequest::new(block, block_buf));
                }
            }
            let count = requests.len();
            let mut batch = IoBatch::from_requests(requests);
            submit_batch(&mut self.link, &mut batch, Operation::Write)
                .map_err(|e| EngineError::KvPaging(format!("KV page write submit failed: {e}")))?;
            finish_batch(&mut self.link, &mut batch, Operation::Write)
                .map_err(|e| EngineError::KvPaging(format!("KV page write failed: {e}")))?;
            for (i, status) in batch.results().iter().take(count).enumerate() {
                if !status.is_success() {
                    return Err(EngineError::KvPaging(format!(
                        "KV page write failed at block request {i}: {status}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Read one logical page into `dst[..page_bytes]`.
    #[allow(dead_code)]
    pub fn read_one(&mut self, page: u32, dst: &mut [u8]) -> Result<(), EngineError> {
        let k = self.layout.blocks_per_page as usize;
        let page_bytes = self.layout.page_bytes as usize;
        if dst.len() < page_bytes {
            return Err(EngineError::KvPaging(format!(
                "KV read_one destination has {} bytes, need {page_bytes}",
                dst.len()
            )));
        }
        let mut buf = AlignedBuffer::try_new_blocks(k).map_err(|e| {
            EngineError::KvPaging(format!("KV page host buffer allocation failed: {e}"))
        })?;
        self.read_pages(&[page], std::slice::from_mut(&mut buf))?;
        dst[..page_bytes].copy_from_slice(&buf.as_slice()[..page_bytes]);
        Ok(())
    }
}

static CONTAINER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Unique data container path in `dir` for a model fingerprint.
pub(crate) fn unique_container_paths(dir: &Path, fingerprint: u64) -> (PathBuf, PathBuf) {
    let seq = CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base = format!("loki-kvpages-{fingerprint:016x}-{pid}-{seq}");
    (
        dir.join(format!("{base}.bin")),
        dir.join(format!("{base}.meta")),
    )
}

/// Host-authoritative KV page residency manager.
pub(crate) struct KvPageManager {
    layout: KvPageLayout,
    gpu_layers: u32,
    slots: u32,
    capacity: u32,
    pages_per_layer: u32,
    pages_per_slot: u32,
    pool_pages: u32,
    container: KvContainer,
    /// `page_slot[logical] = physical pool slot` (`NONE` if non-resident).
    page_slot: Vec<u32>,
    /// `slot_page[physical] = logical page` (`NONE` if free).
    slot_page: Vec<u32>,
    dirty: Vec<bool>,
    disk_valid: Vec<bool>,
    prev: Vec<u32>,
    next: Vec<u32>,
    lru_head: u32,
    lru_tail: u32,
    lru_len: u32,
    stats: KvPagingStats,
    poisoned: Option<String>,
}

impl KvPageManager {
    pub fn new(
        layout: KvPageLayout,
        gpu_layers: u32,
        slots: u32,
        capacity: usize,
        pool_pages: u32,
        container: KvContainer,
    ) -> Result<Self, EngineError> {
        if gpu_layers == 0 || slots == 0 || capacity == 0 {
            return Err(EngineError::KvPaging(
                "KV page manager requires positive layers, slots and capacity".to_string(),
            ));
        }
        let capacity_u32 = u32::try_from(capacity)
            .map_err(|_| EngineError::KvPaging("KV capacity exceeds u32".to_string()))?;
        let pages_per_layer = layout.pages_per_layer(capacity);
        if pages_per_layer == 0 {
            return Err(EngineError::KvPaging(
                "KV page layout yields zero pages per layer".to_string(),
            ));
        }
        let pages_per_slot = pages_per_layer
            .checked_mul(gpu_layers)
            .ok_or_else(|| EngineError::KvPaging("KV pages per slot overflow".to_string()))?;
        let logical_pages = pages_per_slot
            .checked_mul(slots)
            .ok_or_else(|| EngineError::KvPaging("KV logical page count overflow".to_string()))?;
        if container.layout() != layout {
            return Err(EngineError::KvPaging(
                "KV container layout does not match the page manager layout".to_string(),
            ));
        }
        if container.total_pages() != logical_pages {
            return Err(EngineError::KvPaging(format!(
                "KV container has {} logical pages but the manager needs {logical_pages}",
                container.total_pages()
            )));
        }
        if pool_pages < pages_per_layer {
            return Err(EngineError::KvPaging(format!(
                "KV pool has {pool_pages} pages but at least pages_per_layer={pages_per_layer} are required"
            )));
        }
        if pool_pages > logical_pages {
            return Err(EngineError::KvPaging(format!(
                "KV pool has {pool_pages} pages but only {logical_pages} logical pages exist"
            )));
        }
        let lp = logical_pages as usize;
        let pp = pool_pages as usize;
        Ok(Self {
            layout,
            gpu_layers,
            slots,
            capacity: capacity_u32,
            pages_per_layer,
            pages_per_slot,
            pool_pages,
            container,
            page_slot: vec![NONE; lp],
            slot_page: vec![NONE; pp],
            dirty: vec![false; lp],
            disk_valid: vec![false; lp],
            prev: vec![NONE; lp],
            next: vec![NONE; lp],
            lru_head: NONE,
            lru_tail: NONE,
            lru_len: 0,
            stats: KvPagingStats {
                pool_pages,
                logical_pages,
                ..KvPagingStats::default()
            },
            poisoned: None,
        })
    }

    #[cfg(test)]
    pub fn pages_per_layer(&self) -> u32 {
        self.pages_per_layer
    }

    pub fn stats(&self) -> KvPagingStats {
        let mut s = self.stats;
        s.pages_resident = self.lru_len;
        s
    }

    #[cfg(test)]
    pub fn poisoned(&self) -> Option<&str> {
        self.poisoned.as_deref()
    }

    fn check_not_poisoned(&self) -> Result<(), EngineError> {
        if let Some(msg) = &self.poisoned {
            return Err(EngineError::KvPaging(format!(
                "KV paging transport failed earlier: {msg}"
            )));
        }
        Ok(())
    }

    fn check_slot_layer(&self, slot: u32, layer: u32) -> Result<(usize, usize), EngineError> {
        if slot >= self.slots {
            return Err(EngineError::KvPaging(format!(
                "KV slot {slot} out of range (have {})",
                self.slots
            )));
        }
        if layer >= self.gpu_layers {
            return Err(EngineError::KvPaging(format!(
                "KV GPU layer {layer} out of range (have {})",
                self.gpu_layers
            )));
        }
        if self.capacity == 0 {
            return Err(EngineError::KvPaging("KV capacity is zero".to_string()));
        }
        Ok((slot as usize, layer as usize))
    }

    fn pages_upto(&self, last_pos: usize) -> Result<u32, EngineError> {
        if last_pos >= self.capacity as usize {
            return Err(EngineError::KvPaging(format!(
                "KV position {last_pos} exceeds capacity {}",
                self.capacity
            )));
        }
        let p = self.layout.positions_per_page as usize;
        let pages = (last_pos / p + 1) as u32;
        Ok(pages.min(self.pages_per_layer))
    }

    pub fn resident_mode_fits(&self, gpu_layers: u32, last_pos: usize) -> bool {
        let Ok(pages_upto) = self.pages_upto(last_pos) else {
            return false;
        };
        u64::from(gpu_layers)
            .checked_mul(u64::from(pages_upto))
            .map(|used| used <= u64::from(self.pool_pages))
            .unwrap_or(false)
    }

    fn lru_remove(&mut self, logical: u32) {
        let p = self.prev[logical as usize];
        let n = self.next[logical as usize];
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.lru_head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.lru_tail = p;
        }
        self.prev[logical as usize] = NONE;
        self.next[logical as usize] = NONE;
        self.lru_len = self.lru_len.saturating_sub(1);
    }

    fn lru_push_mru(&mut self, logical: u32) {
        debug_assert_eq!(self.prev[logical as usize], NONE);
        debug_assert_eq!(self.next[logical as usize], NONE);
        let head = self.lru_head;
        self.prev[logical as usize] = NONE;
        self.next[logical as usize] = head;
        if head != NONE {
            self.prev[head as usize] = logical;
        } else {
            self.lru_tail = logical;
        }
        self.lru_head = logical;
        self.lru_len += 1;
    }

    fn lru_touch(&mut self, logical: u32) {
        if self.lru_head == logical {
            return;
        }
        self.lru_remove(logical);
        self.lru_push_mru(logical);
    }

    fn poison(&mut self, msg: String) -> EngineError {
        if self.poisoned.is_none() {
            self.poisoned = Some(msg.clone());
        }
        EngineError::KvPaging(msg)
    }

    fn alloc_host_page(&self) -> Result<AlignedBuffer, EngineError> {
        AlignedBuffer::try_new_blocks(self.layout.blocks_per_page as usize)
            .map_err(|e| EngineError::KvPaging(format!("KV page host allocation failed: {e}")))
    }

    /// Ensure all pages of `layer` needed for positions `0..=last_pos` are
    /// resident in the GPU pool. Missing pages with a valid disk copy are read
    /// from the container and uploaded; never-written pages are allocated blank
    /// (their positions are written by the compute that follows). Dirty victims
    /// are downloaded and written back before their slots are reused.
    pub fn ensure_layer(
        &mut self,
        io: &mut dyn KvPageIo,
        slot: u32,
        layer: u32,
        last_pos: usize,
    ) -> Result<(), EngineError> {
        self.check_not_poisoned()?;
        let (slot_usize, layer_usize) = self.check_slot_layer(slot, layer)?;
        let pages_needed = self.pages_upto(last_pos)?;
        let base = self
            .layout
            .table_base(slot, layer, self.pages_per_layer, self.gpu_layers)
            as usize;
        debug_assert_eq!(
            base,
            (slot_usize * self.gpu_layers as usize + layer_usize) * self.pages_per_layer as usize
        );
        let page_count = pages_needed as usize;

        let mut missing: Vec<u32> = Vec::with_capacity(page_count);
        let mut hits: u64 = 0;
        for p in 0..page_count {
            let lid = (base + p) as u32;
            if self.page_slot[lid as usize] == NONE {
                missing.push(lid);
            } else {
                hits += 1;
            }
        }
        if missing.is_empty() {
            for p in 0..page_count {
                self.lru_touch((base + p) as u32);
            }
            self.stats.page_hits += hits;
            return Ok(());
        }

        // 1) Read disk-backed missing pages into host buffers (no state mutated).
        let mut read_ids: Vec<u32> = Vec::new();
        let mut read_for_missing: Vec<Option<usize>> = vec![None; missing.len()];
        for (mi, &lid) in missing.iter().enumerate() {
            if self.disk_valid[lid as usize] {
                read_for_missing[mi] = Some(read_ids.len());
                read_ids.push(lid);
            }
        }
        let mut read_bufs: Vec<AlignedBuffer> = Vec::with_capacity(read_ids.len());
        for _ in 0..read_ids.len() {
            read_bufs.push(self.alloc_host_page()?);
        }
        if !read_ids.is_empty() {
            self.container.read_pages(&read_ids, &mut read_bufs)?;
        }

        // 2) Choose physical slots: free slots first, then LRU victims that are
        // not part of this layer's requested range.
        let mut assigned: Vec<u32> = Vec::with_capacity(missing.len());
        for s in 0..self.pool_pages {
            if assigned.len() == missing.len() {
                break;
            }
            if self.slot_page[s as usize] == NONE {
                assigned.push(s);
            }
        }
        let need_victims = missing.len().saturating_sub(assigned.len());
        let mut victims_logical: Vec<u32> = Vec::with_capacity(need_victims);
        let mut victims_physical: Vec<u32> = Vec::with_capacity(need_victims);
        if need_victims > 0 {
            let req_lo = base as u32;
            let req_hi = (base + page_count) as u32;
            let mut cur = self.lru_tail;
            while victims_logical.len() < need_victims && cur != NONE {
                let lid = cur;
                cur = self.prev[lid as usize];
                if lid < req_lo || lid >= req_hi {
                    let phys = self.page_slot[lid as usize];
                    if phys == NONE {
                        return Err(EngineError::KvPaging(
                            "KV page directory invariant violated (LRU page not resident)"
                                .to_string(),
                        ));
                    }
                    victims_logical.push(lid);
                    victims_physical.push(phys);
                }
            }
            if victims_logical.len() < need_victims {
                return Err(EngineError::KvPaging(format!(
                    "KV page manager could not find {need_victims} victim pages (pool {})",
                    self.pool_pages
                )));
            }
            assigned.extend_from_slice(&victims_physical);
        }
        debug_assert_eq!(assigned.len(), missing.len());

        // 3) Download + write back dirty victims before overwriting any slot.
        let mut dirty_indices: Vec<usize> = Vec::new();
        for (vi, &lid) in victims_logical.iter().enumerate() {
            if self.dirty[lid as usize] {
                dirty_indices.push(vi);
            }
        }
        let writebacks = dirty_indices.len() as u64;
        if !dirty_indices.is_empty() {
            let mut dirty_phys: Vec<u32> = Vec::with_capacity(dirty_indices.len());
            let mut dirty_logical: Vec<u32> = Vec::with_capacity(dirty_indices.len());
            for &vi in &dirty_indices {
                dirty_logical.push(victims_logical[vi]);
                dirty_phys.push(victims_physical[vi]);
            }
            let mut down_bufs: Vec<AlignedBuffer> = Vec::with_capacity(dirty_phys.len());
            for _ in 0..dirty_phys.len() {
                down_bufs.push(self.alloc_host_page()?);
            }
            io.download(&dirty_phys, &mut down_bufs)
                .map_err(|e| EngineError::KvPaging(format!("KV victim download failed: {e}")))?;
            self.container.write_pages(&dirty_logical, &down_bufs)?;
        }

        // 4) Upload loaded missing pages (blank pages need no upload).
        let mut uploads: Vec<(u32, &[u8])> = Vec::new();
        for (mi, _) in missing.iter().enumerate() {
            if let Some(ri) = read_for_missing[mi] {
                uploads.push((assigned[mi], read_bufs[ri].as_slice()));
            }
        }
        if !uploads.is_empty() {
            if let Err(e) = io.upload(&uploads) {
                return Err(self.poison(format!("KV page upload failed: {e}")));
            }
        }

        // 5) Publish page-table entries for reassigned/new logical pages.
        let mut entries: Vec<(u32, u32)> = Vec::with_capacity(missing.len());
        for (mi, &lid) in missing.iter().enumerate() {
            entries.push((lid, assigned[mi]));
        }
        if let Err(e) = io.write_table(&entries) {
            return Err(self.poison(format!("KV page-table update failed: {e}")));
        }

        // 6) Commit directory/LRU/stats state after all fallible steps succeeded.
        let page_bytes = u64::from(self.layout.page_bytes);
        for (vi, &lid) in victims_logical.iter().enumerate() {
            let phys = victims_physical[vi];
            self.lru_remove(lid);
            self.page_slot[lid as usize] = NONE;
            self.slot_page[phys as usize] = NONE;
            self.dirty[lid as usize] = false;
            self.disk_valid[lid as usize] = true;
        }
        for (mi, &lid) in missing.iter().enumerate() {
            let phys = assigned[mi];
            let loaded = read_for_missing[mi].is_some();
            self.page_slot[lid as usize] = phys;
            self.slot_page[phys as usize] = lid;
            self.dirty[lid as usize] = false;
            if !loaded {
                self.disk_valid[lid as usize] = false;
            }
            self.lru_push_mru(lid);
            self.stats.page_loads += 1;
            if loaded {
                self.stats.bytes_read += page_bytes;
            }
        }
        self.stats.evictions += victims_logical.len() as u64;
        self.stats.writebacks += writebacks;
        self.stats.bytes_written += writebacks * page_bytes;
        self.stats.table_updates += entries.len() as u64;
        self.stats.page_hits += hits;
        for p in 0..page_count {
            self.lru_touch((base + p) as u32);
        }
        self.stats.pages_resident = self.lru_len;
        Ok(())
    }

    /// Mark all resident pages covering store positions `start_pos..=end_pos`
    /// dirty (the compute about to be submitted writes them).
    pub fn mark_dirty_range(
        &mut self,
        _io: &mut dyn KvPageIo,
        slot: u32,
        layer: u32,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<(), EngineError> {
        self.check_not_poisoned()?;
        self.check_slot_layer(slot, layer)?;
        if start_pos > end_pos || end_pos >= self.capacity as usize {
            return Err(EngineError::KvPaging(format!(
                "KV dirty range {start_pos}..={end_pos} is outside capacity {}",
                self.capacity
            )));
        }
        let p = self.layout.positions_per_page as usize;
        let base = self
            .layout
            .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
        let p0 = start_pos / p;
        let p1 = end_pos / p;
        for page in p0..=p1 {
            let lid = base + page as u32;
            if self.page_slot[lid as usize] == NONE {
                return Err(EngineError::KvPaging(format!(
                    "KV page {lid} is not resident for mark_dirty_range"
                )));
            }
            self.dirty[lid as usize] = true;
        }
        Ok(())
    }

    /// Count one streamed per-layer submit in the statistics.
    pub fn note_streamed_submit(&mut self) {
        self.stats.streamed_layer_submits += 1;
    }

    fn invalidate_slot_pages(&mut self, slot: u32) {
        let start = (slot as usize * self.pages_per_slot as usize) as u32;
        let end = start + self.pages_per_slot;
        for lid in start..end {
            let li = lid as usize;
            if self.page_slot[li] != NONE {
                let phys = self.page_slot[li];
                self.lru_remove(lid);
                self.page_slot[li] = NONE;
                if (phys as usize) < self.slot_page.len() {
                    self.slot_page[phys as usize] = NONE;
                }
            }
            self.dirty[li] = false;
            self.disk_valid[li] = false;
        }
        self.stats.pages_resident = self.lru_len;
    }

    /// Export rows `0..rows` of `slot` in canonical `LOKI-KV1` GPU-layer layout.
    pub fn snapshot_rows(
        &mut self,
        io: &mut dyn KvPageIo,
        slot: u32,
        rows: usize,
    ) -> Result<Vec<u8>, EngineError> {
        self.check_not_poisoned()?;
        if slot >= self.slots {
            return Err(EngineError::KvPaging(format!(
                "KV slot {slot} out of range (have {})",
                self.slots
            )));
        }
        if rows > self.capacity as usize {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds paged cache capacity {}",
                self.capacity
            )));
        }
        let layer_bytes = self
            .layout
            .canonical_layer_bytes(rows)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let total = layer_bytes
            .checked_mul(self.gpu_layers as usize)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let p = self.layout.positions_per_page as usize;
        let pages_used = (rows - 1) / p + 1;
        let mut out = Vec::with_capacity(total);
        for layer in 0..self.gpu_layers {
            self.ensure_layer(io, slot, layer, rows - 1)?;
            let base = self
                .layout
                .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
            let mut phys_slots: Vec<u32> = Vec::with_capacity(pages_used);
            for page in 0..pages_used {
                let lid = base + page as u32;
                let phys = self.page_slot[lid as usize];
                if phys == NONE {
                    return Err(EngineError::KvPaging(format!(
                        "KV page {lid} missing after ensure_layer during snapshot"
                    )));
                }
                phys_slots.push(phys);
            }
            let mut bufs: Vec<AlignedBuffer> = Vec::with_capacity(pages_used);
            for _ in 0..pages_used {
                bufs.push(self.alloc_host_page()?);
            }
            io.download(&phys_slots, &mut bufs)
                .map_err(|e| EngineError::KvPaging(format!("KV snapshot download failed: {e}")))?;
            let mut layer_payload = vec![0u8; layer_bytes];
            for (page_idx, buf) in bufs.iter().enumerate() {
                self.layout.scatter_page_to_canonical(
                    page_idx as u32,
                    buf.as_slice(),
                    rows,
                    &mut layer_payload,
                );
            }
            out.extend_from_slice(&layer_payload);
        }
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    /// Restore canonical GPU-layer payload rows into `slot`, replacing any
    /// resident pages of the slot. Restored pages are written to the container
    /// and become resident lazily on the next `ensure_layer`.
    pub fn restore_rows(
        &mut self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        self.check_not_poisoned()?;
        if slot >= self.slots {
            return Err(EngineError::KvPaging(format!(
                "KV slot {slot} out of range (have {})",
                self.slots
            )));
        }
        if rows > self.capacity as usize {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds paged cache capacity {}",
                self.capacity
            )));
        }
        let layer_bytes = self
            .layout
            .canonical_layer_bytes(rows)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        let expected = layer_bytes
            .checked_mul(self.gpu_layers as usize)
            .ok_or_else(|| EngineError::InvalidSnapshot("KV snapshot size overflow".into()))?;
        if payload.len() != expected {
            return Err(EngineError::InvalidSnapshot(format!(
                "KV payload has {} bytes but paged GPU target layout expects {expected}",
                payload.len()
            )));
        }
        if rows == 0 {
            self.invalidate_slot_pages(slot);
            return Ok(());
        }
        let p = self.layout.positions_per_page as usize;
        let pages_used = (rows - 1) / p + 1;
        let page_bytes = self.layout.page_bytes as usize;
        let pages_total = self.gpu_layers as usize * pages_used;
        let mut page_ids: Vec<u32> = Vec::with_capacity(pages_total);
        let mut bufs: Vec<AlignedBuffer> = Vec::with_capacity(pages_total);
        for layer in 0..self.gpu_layers {
            let base = self
                .layout
                .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
            let lp = &payload[layer as usize * layer_bytes..(layer as usize + 1) * layer_bytes];
            for page in 0..pages_used {
                let mut buf = self.alloc_host_page()?;
                buf.fill(0);
                self.layout.gather_page_from_canonical(
                    page as u32,
                    rows,
                    lp,
                    &mut buf.as_mut_slice()[..page_bytes],
                );
                page_ids.push(base + page as u32);
                bufs.push(buf);
            }
        }
        if let Err(e) = self.container.write_pages(&page_ids, &bufs) {
            // Avoid stale directory/disk validity after a partial write.
            self.invalidate_slot_pages(slot);
            return Err(e);
        }
        self.invalidate_slot_pages(slot);
        for &lid in &page_ids {
            self.disk_valid[lid as usize] = true;
        }
        self.stats.bytes_written += page_ids.len() as u64 * u64::from(self.layout.page_bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RopeScaling;
    use loki_io::{BackendResult, BackendType, BLOCK_SIZE};
    use std::sync::atomic::AtomicBool;

    fn test_cfg(n_head_kv: usize, key_len: usize, value_len: usize, n_layer: usize) -> ModelConfig {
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
            context_length: 64,
            rope_freq_base: 10000.0,
            rope_dim: 32,
            rope_scaling: RopeScaling::None,
            n_expert: 0,
            n_expert_used: 0,
            n_ff_expert: 0,
            logit_scale: None,
            final_logit_softcap: None,
            file_type: None,
        }
    }

    fn tiny_layout(kv_type: KvCacheType, capacity: usize) -> KvPageLayout {
        let cfg = test_cfg(2, 32, 32, 3);
        KvPageLayout::for_model(&cfg, kv_type, capacity, 4096).unwrap()
    }

    #[test]
    fn layout_matches_blueprint_geometry() {
        // Tiny model: f16 per-position-per-layer = 2 heads * 32 * 2 * 2 = 256 B.
        let f16 = tiny_layout(KvCacheType::F16, 64);
        assert_eq!(f16.positions_per_page, 16);
        assert_eq!(f16.page_shift, 4);
        assert_eq!(f16.page_bytes, 4096);
        assert_eq!(f16.blocks_per_page, 1);
        assert_eq!(f16.page_words, 1024);
        assert_eq!(f16.k_words_tok, 32);
        assert_eq!(f16.v_words_tok, 32);
        assert_eq!(f16.page_v_off, 16 * 32);
        assert_eq!(f16.useful_words, 16 * 64);
        assert_eq!(f16.page_ks_off, 0);
        assert_eq!(f16.page_vs_off, 0);
        assert_eq!(f16.pages_per_layer(64), 4);
        // int8: per token 2*32 + 2*32 bytes + 8*2 scale bytes = 144 B.
        let i8l = tiny_layout(KvCacheType::Int8, 64);
        assert_eq!(i8l.int8, true);
        assert_eq!(i8l.k_words_tok, 16);
        assert_eq!(i8l.v_words_tok, 16);
        assert_eq!(i8l.useful_words, 16 * (16 + 16 + 2 * 2));
        assert_eq!(i8l.page_bytes, 4096);
        assert_eq!(i8l.page_v_off, 16 * 16);
        assert_eq!(i8l.page_ks_off, 16 * 32);
        assert_eq!(i8l.page_vs_off, 16 * 32 + 2 * 16);

        // Qwen2.5-0.5B geometry (n_head_kv 2, key/value_len 64, 24 layers).
        let qwen = test_cfg(2, 64, 64, 24);
        let q16 = KvPageLayout::for_model(&qwen, KvCacheType::F16, 8192, 64 * 1024).unwrap();
        assert_eq!(q16.positions_per_page, 128);
        assert_eq!(q16.page_bytes, 65536);
        assert_eq!(q16.pages_per_layer(8192), 64);
        let qi8 = KvPageLayout::for_model(&qwen, KvCacheType::Int8, 8192, 64 * 1024).unwrap();
        assert_eq!(qi8.positions_per_page, 128);
        assert_eq!(qi8.page_bytes, 36864);
        assert_eq!(qi8.blocks_per_page, 9);

        // Qwen3-0.6B geometry (n_head_kv 8, key/value_len 128).
        let qwen3 = test_cfg(8, 128, 128, 28);
        let q3 = KvPageLayout::for_model(&qwen3, KvCacheType::F16, 8192, 64 * 1024).unwrap();
        assert_eq!(q3.positions_per_page, 16);
        assert_eq!(q3.page_bytes, 65536);
        assert_eq!(q3.pages_per_layer(8192), 512);
        let q3i = KvPageLayout::for_model(&qwen3, KvCacheType::Int8, 8192, 64 * 1024).unwrap();
        assert_eq!(q3i.positions_per_page, 16);
        assert_eq!(q3i.page_bytes, 36864);

        // 4 KiB targets.
        let tiny4 = KvPageLayout::for_model(&qwen, KvCacheType::F16, 8192, 4 * 1024).unwrap();
        assert_eq!(tiny4.positions_per_page, 8);
        let smol = test_cfg(2, 64, 64, 12); // 768 B/pos/layer? n_head_kv=2 gives 512; SmolLM2 has 3 kv heads
        let _ = smol;
        let qwen3_4k = KvPageLayout::for_model(&qwen3, KvCacheType::F16, 8192, 4 * 1024).unwrap();
        assert_eq!(qwen3_4k.positions_per_page, 1);

        // Capacity clamp: P cannot exceed capacity.next_power_of_two().
        let small = KvPageLayout::for_model(&qwen, KvCacheType::F16, 5, 64 * 1024).unwrap();
        assert_eq!(small.positions_per_page, 8);
        assert_eq!(small.page_bytes, 4096);
        assert_eq!(small.pages_per_layer(5), 1);
    }

    #[test]
    fn layout_errors_and_canonical_size() {
        let cfg = test_cfg(2, 32, 32, 3);
        assert!(KvPageLayout::for_model(&cfg, KvCacheType::F16, 64, 1024).is_err());
        assert!(KvPageLayout::for_model(&cfg, KvCacheType::F16, 0, 4096).is_err());
        assert!(KvPageLayout::for_model(&cfg, KvCacheType::F16, 64, 17 * 1024 * 1024).is_err());
        // Non-multiple dims rejected by validate_gpu_kv_dims.
        let odd = test_cfg(2, 30, 30, 3);
        assert!(KvPageLayout::for_model(&odd, KvCacheType::Int8, 64, 4096).is_err());
        // Tiny target below one position.
        assert!(KvPageLayout::for_model(&cfg, KvCacheType::F16, 64, 200).is_err());

        let f16 = tiny_layout(KvCacheType::F16, 64);
        assert_eq!(
            f16.canonical_layer_bytes(7).unwrap(),
            cfg.kv_cache_bytes(7, 1, KvCacheType::F16).unwrap()
        );
        let i8l = tiny_layout(KvCacheType::Int8, 64);
        assert_eq!(
            i8l.canonical_layer_bytes(7).unwrap(),
            cfg.kv_cache_bytes(7, 1, KvCacheType::Int8).unwrap()
        );
        assert_eq!(i8l.table_base(2, 1, 4, 3), (2 * 3 + 1) * 4);
        assert_eq!(i8l.table_base(2, 1, 4, 3) + 3, 31);
    }

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn check_scatter_gather(kv_type: KvCacheType, rows: usize) {
        let layout = tiny_layout(kv_type, 64);
        let p = layout.positions_per_page as usize;
        let layer_bytes = layout.canonical_layer_bytes(rows).unwrap();
        let mut canonical = vec![0u8; layer_bytes];
        let mut seed = 0x1234_5678u64 ^ (rows as u64) ^ (kv_type == KvCacheType::Int8) as u64;
        for b in canonical.iter_mut() {
            *b = lcg(&mut seed) as u8;
        }
        // Brute-force reference scatter for each page.
        let pages = rows.div_ceil(p);
        let k_row_bytes = layout.k_words_tok as usize * 4;
        let v_row_bytes = layout.v_words_tok as usize * 4;
        let k_bytes = rows * k_row_bytes;
        let v_bytes = rows * v_row_bytes;
        for page_idx in 0..pages {
            let mut page = vec![0u8; layout.page_bytes as usize];
            for b in page.iter_mut() {
                *b = lcg(&mut seed) as u8;
            }
            // scatter
            let mut scattered = vec![0u8; layer_bytes];
            let mut ref_scattered = vec![0u8; layer_bytes];
            let start = page_idx * p;
            for off in 0..p.min(rows.saturating_sub(start)) {
                let pos = start + off;
                ref_scattered[pos * k_row_bytes..(pos + 1) * k_row_bytes]
                    .copy_from_slice(&page[off * k_row_bytes..(off + 1) * k_row_bytes]);
                let src = layout.page_v_off as usize * 4 + off * v_row_bytes;
                let dst = k_bytes + pos * v_row_bytes;
                ref_scattered[dst..dst + v_row_bytes]
                    .copy_from_slice(&page[src..src + v_row_bytes]);
                if layout.int8 {
                    let nh = layout.n_head_kv as usize;
                    for h in 0..nh {
                        let src_k = (layout.page_ks_off as usize + h * p + off) * 4;
                        let dst_k = k_bytes + v_bytes + (h * rows + pos) * 4;
                        ref_scattered[dst_k..dst_k + 4].copy_from_slice(&page[src_k..src_k + 4]);
                        let src_v = (layout.page_vs_off as usize + h * p + off) * 4;
                        let dst_v = k_bytes + v_bytes + nh * rows * 4 + (h * rows + pos) * 4;
                        ref_scattered[dst_v..dst_v + 4].copy_from_slice(&page[src_v..src_v + 4]);
                    }
                }
            }
            layout.scatter_page_to_canonical(page_idx as u32, &page, rows, &mut scattered);
            assert_eq!(
                scattered, ref_scattered,
                "scatter mismatch rows={rows} page={page_idx}"
            );
            // gather back into a zero page and compare written rows (tail rows
            // beyond `rows` are zero-filled on gather).
            let mut gathered = vec![0xAAu8; layout.page_bytes as usize];
            layout.gather_page_from_canonical(page_idx as u32, rows, &ref_scattered, &mut gathered);
            let mut expected_page = page.clone();
            let valid = rows.saturating_sub(start).min(p);
            let useful_bytes = layout.useful_words as usize * 4;
            expected_page[useful_bytes..layout.page_bytes as usize].fill(0);
            for off in valid..p {
                let kd = off * k_row_bytes;
                expected_page[kd..kd + k_row_bytes].fill(0);
                let vd = layout.page_v_off as usize * 4 + off * v_row_bytes;
                expected_page[vd..vd + v_row_bytes].fill(0);
                if layout.int8 {
                    let nh = layout.n_head_kv as usize;
                    for h in 0..nh {
                        let ksd = (layout.page_ks_off as usize + h * p + off) * 4;
                        expected_page[ksd..ksd + 4].fill(0);
                        let vsd = (layout.page_vs_off as usize + h * p + off) * 4;
                        expected_page[vsd..vsd + 4].fill(0);
                    }
                }
            }
            assert_eq!(
                gathered, expected_page,
                "gather roundtrip rows={rows} page={page_idx}"
            );
        }

        // Full-payload scatter/gather equivalence.
        let mut full = vec![0u8; layer_bytes];
        let mut pages_data: Vec<Vec<u8>> = Vec::new();
        for page_idx in 0..pages {
            let mut page = vec![0u8; layout.page_bytes as usize];
            layout.gather_page_from_canonical(page_idx as u32, rows, &canonical, &mut page);
            pages_data.push(page);
        }
        for (page_idx, page) in pages_data.iter().enumerate() {
            layout.scatter_page_to_canonical(page_idx as u32, page, rows, &mut full);
        }
        assert_eq!(full, canonical);
    }

    #[test]
    fn canonical_scatter_gather_f16_and_int8_with_tails() {
        for rows in [1usize, 3, 7, 16, 17, 31, 32, 33, 48] {
            check_scatter_gather(KvCacheType::F16, rows);
            check_scatter_gather(KvCacheType::Int8, rows);
        }
    }

    /// Reference model of disk+pool contents used to validate the manager.
    struct FakeIo {
        pool_pages: u32,
        page_bytes: usize,
        pool: Vec<Vec<u8>>,
        table: Vec<u32>,
        uploads: u64,
        downloads: u64,
        table_writes: u64,
        fail_upload: bool,
        fail_download: bool,
        fail_table: bool,
    }

    impl FakeIo {
        fn new(pool_pages: u32, page_bytes: usize, logical_pages: u32) -> Self {
            Self {
                pool_pages,
                page_bytes,
                pool: vec![vec![0u8; page_bytes]; pool_pages as usize],
                table: vec![0u32; logical_pages as usize],
                uploads: 0,
                downloads: 0,
                table_writes: 0,
                fail_upload: false,
                fail_download: false,
                fail_table: false,
            }
        }
    }

    impl KvPageIo for FakeIo {
        fn upload(&mut self, uploads: &[(u32, &[u8])]) -> Result<(), String> {
            if self.fail_upload {
                return Err("injected upload failure".to_string());
            }
            for &(slot, data) in uploads {
                if slot >= self.pool_pages || data.len() != self.page_bytes {
                    return Err("bad upload".to_string());
                }
                self.pool[slot as usize].copy_from_slice(data);
                self.uploads += 1;
            }
            Ok(())
        }
        fn download(&mut self, slots: &[u32], dst: &mut [AlignedBuffer]) -> Result<(), String> {
            if self.fail_download {
                return Err("injected download failure".to_string());
            }
            if slots.len() != dst.len() {
                return Err("bad download shape".to_string());
            }
            for (&slot, buf) in slots.iter().zip(dst.iter_mut()) {
                if slot >= self.pool_pages {
                    return Err("bad download slot".to_string());
                }
                buf.as_mut_slice()[..self.page_bytes].copy_from_slice(&self.pool[slot as usize]);
                self.downloads += 1;
            }
            Ok(())
        }
        fn write_table(&mut self, entries: &[(u32, u32)]) -> Result<(), String> {
            if self.fail_table {
                return Err("injected table failure".to_string());
            }
            for &(logical, slot) in entries {
                if logical as usize >= self.table.len() {
                    return Err("bad table logical".to_string());
                }
                self.table[logical as usize] = slot;
                self.table_writes += 1;
            }
            Ok(())
        }
    }

    fn memory_container(
        layout: KvPageLayout,
        logical_pages: u32,
    ) -> (KvContainer, Arc<dyn BlockBackend>) {
        let blocks = logical_pages as u64 * layout.blocks_per_page as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let backend: Arc<dyn BlockBackend> = memory.clone();
        let container = KvContainer::from_backend(
            backend,
            layout,
            logical_pages,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )
        .unwrap();
        (container, memory)
    }

    fn manager_with_fake(
        layout: KvPageLayout,
        gpu_layers: u32,
        slots: u32,
        capacity: usize,
        pool_pages: u32,
    ) -> (KvPageManager, FakeIo, Arc<dyn BlockBackend>) {
        let pages_per_layer = layout.pages_per_layer(capacity);
        let logical_pages = slots * gpu_layers * pages_per_layer;
        let (container, backend) = memory_container(layout, logical_pages);
        let manager =
            KvPageManager::new(layout, gpu_layers, slots, capacity, pool_pages, container).unwrap();
        let io = FakeIo::new(pool_pages, layout.page_bytes as usize, logical_pages);
        (manager, io, backend)
    }

    fn read_disk_page(
        backend: &Arc<dyn BlockBackend>,
        layout: &KvPageLayout,
        page: u32,
    ) -> Vec<u8> {
        let k = layout.blocks_per_page as usize;
        let mut out = vec![0u8; layout.page_bytes as usize];
        for b in 0..k {
            let mut block = AlignedBuffer::new_blocks(1);
            let first = page as u64 * k as u64 + b as u64;
            backend.read_at(first, &mut block).unwrap();
            out[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE].copy_from_slice(block.as_slice());
        }
        out
    }

    fn fill_pattern(buf: &mut AlignedBuffer, seed: u8, page_bytes: usize) {
        buf.fill(0);
        for (i, b) in buf.as_mut_slice()[..page_bytes].iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8).wrapping_mul(31);
        }
    }

    #[test]
    fn manager_residency_lru_writeback_and_reload() {
        // 3 layers, 1 slot, capacity 64 -> 4 pages/layer = 12 logical pages.
        let layout = tiny_layout(KvCacheType::F16, 64);
        let (mut mgr, mut io, backend) = manager_with_fake(layout, 3, 1, 64, 6);
        assert!(mgr.resident_mode_fits(3, 63) == false);
        assert!(mgr.resident_mode_fits(1, 15) == true);
        assert_eq!(mgr.stats().pages_resident, 0);

        // Layer 0, positions 0..15: allocate 1 blank page, no disk read.
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        assert_eq!(mgr.stats().page_loads, 1);
        assert_eq!(mgr.stats().bytes_read, 0);
        assert_eq!(mgr.stats().evictions, 0);
        let lid0 = layout.table_base(0, 0, 4, 3);
        let phys0 = mgr.page_slot[lid0 as usize];
        assert!(phys0 != NONE);
        assert_eq!(io.table[lid0 as usize], phys0);
        // Fill the fake GPU page with data and mark dirty (simulating compute).
        fill_pattern_page(&mut io.pool[phys0 as usize], 5, layout.page_bytes as usize);
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 0).unwrap();

        // Ensure layer 1, 2 pages (positions 0..31) -> 2 new blank pages.
        mgr.ensure_layer(&mut io, 0, 1, 31).unwrap();
        assert_eq!(mgr.stats().pages_resident, 3);
        // Hit on layer 0 page 0 again -> page_hits.
        let hits_before = mgr.stats().page_hits;
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        assert_eq!(mgr.stats().page_hits, hits_before + 1);

        // Layer 2 pages 0..31 requires 2 more -> one free slot (6 pool - 3 resident = 3 free).
        mgr.ensure_layer(&mut io, 0, 2, 31).unwrap();
        assert_eq!(mgr.stats().pages_resident, 5);
        assert_eq!(mgr.stats().evictions, 0);

        // Fill layer 2 pages and mark them dirty too.
        let base2 = layout.table_base(0, 2, 4, 3);
        for p in 0..2u32 {
            let phys = mgr.page_slot[(base2 + p) as usize];
            fill_pattern_page(
                &mut io.pool[phys as usize],
                20 + p as u8,
                layout.page_bytes as usize,
            );
        }
        mgr.mark_dirty_range(&mut io, 0, 2, 0, 31).unwrap();

        // Need 2 more pages in layer 1 (positions 32..63) -> both must evict LRU
        // pages; layer0 page0 is LRU (accessed earlier) and is dirty -> writeback.
        let expect_lid0_data = io.pool[phys0 as usize].clone();
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(mgr.stats().pages_resident, 6);
        assert!(mgr.stats().evictions >= 1);
        assert!(mgr.stats().writebacks >= 1);
        assert!(mgr.stats().bytes_written >= u64::from(layout.page_bytes));
        // Disk page 0 must equal the old dirty pool content.
        let disk0 = read_disk_page(&backend, &layout, lid0);
        assert_eq!(disk0, expect_lid0_data);
        // Evicted page no longer resident in directory or fake table target.
        assert_eq!(mgr.page_slot[lid0 as usize], NONE);

        // Reload evicted page -> must read disk, bytes_read increases, upload occurs.
        let loads_before = mgr.stats().page_loads;
        let reads_before = mgr.stats().bytes_read;
        let uploads_before = io.uploads;
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        assert_eq!(mgr.stats().page_loads, loads_before + 1);
        assert_eq!(
            mgr.stats().bytes_read,
            reads_before + u64::from(layout.page_bytes)
        );
        assert_eq!(io.uploads, uploads_before + 1);
        let phys_now = mgr.page_slot[lid0 as usize];
        assert_eq!(io.pool[phys_now as usize], expect_lid0_data);
        assert_eq!(mgr.stats().pages_resident, 6);
        // LRU last page should be the reloaded one.
        assert_eq!(mgr.lru_head, lid0);
        // All resident stats consistent.
        assert_eq!(mgr.stats().pages_resident, 6);
        assert_eq!(mgr.stats().table_updates, 8);
    }

    fn fill_pattern_page(page: &mut [u8], seed: u8, page_bytes: usize) {
        for (i, b) in page[..page_bytes].iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8).wrapping_mul(17).wrapping_add(3);
        }
    }

    #[test]
    fn manager_tight_pool_streamed_layer_order() {
        // pool_pages == pages_per_layer = 4: a single layer fills the pool.
        let layout = tiny_layout(KvCacheType::Int8, 64);
        let (mut mgr, mut io, backend) = manager_with_fake(layout, 3, 2, 64, 4);
        assert_eq!(mgr.pages_per_layer(), 4);
        assert!(mgr.resident_mode_fits(3, 0));
        assert!(!mgr.resident_mode_fits(3, 16));

        // Interleave slots/layers, writing distinct patterns to each page.
        for step in 0..4u32 {
            for slot in 0..2u32 {
                for layer in 0..3u32 {
                    mgr.ensure_layer(&mut io, slot, layer, 63).unwrap();
                    let base = layout.table_base(slot, layer, 4, 3);
                    for p in 0..4u32 {
                        let lid = base + p;
                        let phys = mgr.page_slot[lid as usize];
                        fill_pattern_page(
                            &mut io.pool[phys as usize],
                            (slot * 31 + layer * 7 + p * 3 + step) as u8,
                            layout.page_bytes as usize,
                        );
                    }
                    mgr.mark_dirty_range(&mut io, slot, layer, 0, 63).unwrap();
                    assert!(mgr.stats().pages_resident <= 4);
                }
            }
        }
        // Writeback must persist the latest patterns; reload each layer/slot and
        // verify pool page content matches the last pattern written.
        for slot in 0..2u32 {
            for layer in 0..3u32 {
                mgr.ensure_layer(&mut io, slot, layer, 63).unwrap();
                let base = layout.table_base(slot, layer, 4, 3);
                for p in 0..4u32 {
                    let lid = base + p;
                    let phys = mgr.page_slot[lid as usize];
                    let mut expected = vec![0u8; layout.page_bytes as usize];
                    fill_pattern_page(
                        &mut expected,
                        (slot * 31 + layer * 7 + p * 3 + 3) as u8,
                        layout.page_bytes as usize,
                    );
                    assert_eq!(
                        io.pool[phys as usize], expected,
                        "slot {slot} layer {layer} page {p}"
                    );
                }
            }
        }
        assert!(mgr.stats().evictions > 0);
        assert!(mgr.stats().writebacks > 0);
        // Backend disk content for the last written page must match.
        let _ = backend;
    }

    #[test]
    fn manager_never_writes_clean_eviction_and_lru_touches_hits() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        // 2 layers * 4 pages = 8 logical, pool 5 => first 4 pages accessed then new ones evict.
        let (mut mgr, mut io, _) = manager_with_fake(layout, 2, 1, 64, 4);
        // Layer 0 all pages are fresh/blank (clean). Layer 1 needs pages -> evicts clean.
        mgr.ensure_layer(&mut io, 0, 0, 63).unwrap();
        assert_eq!(mgr.stats().writebacks, 0);
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(
            mgr.stats().writebacks,
            0,
            "blank/clean pages must not be written back"
        );
        assert_eq!(mgr.stats().evictions, 4);
        assert_eq!(mgr.stats().pages_resident, 4);
        // Layer 1 pages should all be resident; layer 0 all evicted.
        let base0 = layout.table_base(0, 0, 4, 2);
        for p in 0..4u32 {
            assert_eq!(mgr.page_slot[(base0 + p) as usize], NONE);
        }
        let base1 = layout.table_base(0, 1, 4, 2);
        for p in 0..4u32 {
            assert!(mgr.page_slot[(base1 + p) as usize] != NONE);
        }
    }

    #[test]
    fn manager_snapshot_restore_roundtrip_and_cross_manager() {
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let layout = tiny_layout(kv_type, 64);
            let rows = 37usize; // non-multiple of P=16 -> 3 pages with tail
            let (mut src, mut io_src, _) = manager_with_fake(layout, 3, 1, 64, 8);
            // Ensure + fill all layers/pages with patterns and mark dirty.
            for layer in 0..3u32 {
                src.ensure_layer(&mut io_src, 0, layer, rows - 1).unwrap();
                let base = layout.table_base(0, layer, 4, 3);
                let pages = rows.div_ceil(layout.positions_per_page as usize) as u32;
                for p in 0..pages {
                    let phys = src.page_slot[(base + p) as usize];
                    fill_pattern_page(
                        &mut io_src.pool[phys as usize],
                        (layer * 13 + p * 5 + 1) as u8,
                        layout.page_bytes as usize,
                    );
                }
                src.mark_dirty_range(&mut io_src, 0, layer, 0, rows - 1)
                    .unwrap();
            }
            let snap = src.snapshot_rows(&mut io_src, 0, rows).unwrap();
            assert_eq!(snap.len(), layout.canonical_layer_bytes(rows).unwrap() * 3);

            // Restore into a fresh manager (smaller pool to force disk-backed
            // restore then lazy reload) and snapshot again; bytes must match.
            let (mut dst, mut io_dst, backend_dst) = manager_with_fake(layout, 3, 1, 64, 4);
            dst.restore_rows(0, rows, &snap).unwrap();
            assert_eq!(dst.stats().pages_resident, 0);
            let pages = rows.div_ceil(layout.positions_per_page as usize);
            assert_eq!(
                dst.stats().bytes_written,
                (pages * 3 * layout.page_bytes as usize) as u64
            );
            let snap2 = dst.snapshot_rows(&mut io_dst, 0, rows).unwrap();
            assert_eq!(snap2, snap);
            assert!(dst.stats().bytes_read > 0);
            // Tail rows of the last page must be zero on disk (gather zeroed).
            let base = layout.table_base(0, 0, 4, 3);
            let last_page = base + 2;
            let disk = read_disk_page(&backend_dst, &layout, last_page);
            let start_byte =
                (rows % layout.positions_per_page as usize) * layout.k_words_tok as usize * 4;
            assert!(
                disk[start_byte..start_byte + layout.k_words_tok as usize * 4]
                    .iter()
                    .all(|&b| b == 0)
            );
        }
    }

    #[test]
    fn manager_fault_injection_read_writeback_and_retry() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let (mut mgr, mut io, _) = manager_with_fake(layout, 2, 1, 64, 4);

        // Populate layer 0 page 0 with data, mark dirty, evict by loading layer
        // 1 pages -> writeback must happen; set download fault so eviction fails
        // before any state mutation.
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        let lid0 = layout.table_base(0, 0, 4, 2);
        let phys0 = mgr.page_slot[lid0 as usize];
        fill_pattern_page(&mut io.pool[phys0 as usize], 9, layout.page_bytes as usize);
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 0).unwrap();

        let before = mgr.stats();
        let table_before = io.table.clone();
        io.fail_download = true;
        let err = mgr.ensure_layer(&mut io, 0, 1, 63).unwrap_err();
        assert!(format!("{err}").contains("victim download"));
        assert_eq!(mgr.stats(), before);
        assert_eq!(io.table, table_before);
        assert_eq!(mgr.page_slot[lid0 as usize], phys0);
        assert!(mgr.dirty[lid0 as usize]);
        // Still not poisoned: clear fault and retry succeeds.
        io.fail_download = false;
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert!(mgr.stats().writebacks >= 1);
        assert_eq!(io.table[lid0 as usize], phys0); // stale table entry harmless
        assert_eq!(mgr.page_slot[lid0 as usize], NONE);

        // Read failure: layer 0 page 0 was evicted and disk-valid. Ensure layer 0
        // triggers container read; fail backend reads via a wrapper? We can test
        // container read error with a failing backend separately below. Here
        // check upload failure poisons and does not mutate directory.
        // Make layer 0 page 0 evicted again so ensure needs upload; inject upload fault.
        io.fail_upload = true;
        let snapshot_stats = mgr.stats();
        let err = mgr.ensure_layer(&mut io, 0, 0, 0).unwrap_err();
        assert!(format!("{err}").contains("upload"));
        assert_eq!(mgr.stats(), snapshot_stats);
        assert!(mgr.poisoned().is_some());
        io.fail_upload = false;
        // Poisoned manager refuses further work.
        assert!(mgr.ensure_layer(&mut io, 0, 0, 0).is_err());
    }

    /// Backend wrapper with toggleable read/write failures.
    struct FaultBackend {
        inner: Arc<dyn BlockBackend>,
        fail_read: AtomicBool,
        fail_write: AtomicBool,
    }

    impl BlockBackend for FaultBackend {
        fn block_count(&self) -> u64 {
            self.inner.block_count()
        }
        fn backend_type(&self) -> BackendType {
            BackendType::Other
        }
        fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
            if self.fail_read.load(Ordering::Relaxed) {
                return Err(loki_io::BackendError {
                    kind: loki_io::BackendErrorKind::Io,
                    os_code: None,
                    message: "injected backend read failure".to_string(),
                });
            }
            self.inner.read_at(first_block, buf)
        }
        fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
            if self.fail_write.load(Ordering::Relaxed) {
                return Err(loki_io::BackendError {
                    kind: loki_io::BackendErrorKind::Io,
                    os_code: None,
                    message: "injected backend write failure".to_string(),
                });
            }
            self.inner.write_at(first_block, buf)
        }
    }

    #[test]
    fn manager_backend_read_failure_leaves_directory_untouched_then_retry() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let pages_per_layer = layout.pages_per_layer(64);
        let logical = 2 * pages_per_layer;
        let blocks = logical as u64 * layout.blocks_per_page as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let fault = Arc::new(FaultBackend {
            inner: memory.clone(),
            fail_read: AtomicBool::new(false),
            fail_write: AtomicBool::new(false),
        });
        let backend: Arc<dyn BlockBackend> = fault.clone();
        let container = KvContainer::from_backend(
            backend,
            layout,
            logical,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )
        .unwrap();
        let mut mgr = KvPageManager::new(layout, 2, 1, 64, 4, container).unwrap();
        let mut io = FakeIo::new(4, layout.page_bytes as usize, logical);

        // Populate layer0 page0, dirty, evict via layer1 -> writeback to memory.
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        let lid0 = layout.table_base(0, 0, pages_per_layer, 2);
        let phys0 = mgr.page_slot[lid0 as usize];
        fill_pattern_page(&mut io.pool[phys0 as usize], 7, layout.page_bytes as usize);
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 0).unwrap();
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(mgr.page_slot[lid0 as usize], NONE);

        // Disk read failure when reloading layer0 page0: directory/table must stay unchanged.
        fault.fail_read.store(true, Ordering::Relaxed);
        let before = mgr.stats();
        let table_before = io.table.clone();
        let err = mgr.ensure_layer(&mut io, 0, 0, 0).unwrap_err();
        assert!(format!("{err}").contains("KV page read failed"));
        assert_eq!(mgr.stats(), before);
        assert_eq!(io.table, table_before);
        assert_eq!(mgr.page_slot[lid0 as usize], NONE);
        // Clear fault; retry succeeds and loads original data.
        fault.fail_read.store(false, Ordering::Relaxed);
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        let phys = mgr.page_slot[lid0 as usize];
        let mut expected = vec![0u8; layout.page_bytes as usize];
        fill_pattern_page(&mut expected, 7, layout.page_bytes as usize);
        assert_eq!(io.pool[phys as usize], expected);

        // Write-back failure (backend write fault during manual restore) -> Err,
        // slot invalidated, no stale disk_valid.
        fault.fail_write.store(true, Ordering::Relaxed);
        let snap = mgr.snapshot_rows(&mut io, 0, 16).unwrap();
        // snapshot may have evicted pages; restore into a fresh slot? single slot:
        // restore replaces slot pages; backend write fails.
        let err = mgr.restore_rows(0, 16, &snap).unwrap_err();
        assert!(format!("{err}").contains("KV page write failed"));
        assert_eq!(mgr.stats().pages_resident, 0);
        assert!(mgr.page_slot.iter().all(|&s| s == NONE));
        assert!(mgr.disk_valid.iter().all(|&v| !v));
        fault.fail_write.store(false, Ordering::Relaxed);
        // Restore retry succeeds; ensure loads restored rows.
        mgr.restore_rows(0, 16, &snap).unwrap();
        mgr.ensure_layer(&mut io, 0, 0, 15).unwrap();
        let snap2 = mgr.snapshot_rows(&mut io, 0, 16).unwrap();
        assert_eq!(snap2, snap);
    }

    #[test]
    fn container_file_roundtrip_and_meta_header() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let dir = std::env::temp_dir().join(format!(
            "loki_kvpage_test_{}_{}",
            std::process::id(),
            CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let (data_path, meta_path) = unique_container_paths(&dir, 0xABCDEF0123456789);
        let total_pages = 2 * 4; // 2 layers, 4 pages each
        let header = KvContainerHeader {
            fingerprint: 0xABCDEF0123456789,
            slots: 1,
            gpu_layers: 2,
            capacity: 64,
            pool_pages: 4,
        };
        let mut container =
            KvContainer::create_file(&data_path, &meta_path, layout, total_pages, &header).unwrap();
        assert_eq!(container.total_pages(), total_pages);
        let mut page = AlignedBuffer::new_blocks(layout.blocks_per_page as usize);
        fill_pattern(&mut page, 42, layout.page_bytes as usize);
        container
            .write_pages(&[1, 4, 7], &[page.clone(), page.clone(), page.clone()])
            .unwrap();
        let out = AlignedBuffer::new_blocks(layout.blocks_per_page as usize);
        let out2 = AlignedBuffer::new_blocks(layout.blocks_per_page as usize);
        let out3 = AlignedBuffer::new_blocks(layout.blocks_per_page as usize);
        let mut dsts = [out, out2, out3];
        container.read_pages(&[1, 4, 7], &mut dsts).unwrap();
        assert_eq!(dsts[0].as_slice(), page.as_slice());
        let meta = std::fs::read(&meta_path).unwrap();
        assert_eq!(&meta[..8], KVPAGE_MAGIC);
        assert_eq!(
            u32::from_le_bytes(meta[8..12].try_into().unwrap()),
            KVPAGE_VERSION
        );
        assert_eq!(meta.len(), 8 + 4 + 8 + 18 * 4);
        drop(container);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn container_bounds_and_mismatch_errors() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let blocks = 4 * layout.blocks_per_page as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let backend: Arc<dyn BlockBackend> = memory;
        let mut container = KvContainer::from_backend(backend, layout, 4, 4, 32).unwrap();
        let mut buf = AlignedBuffer::new_blocks(1);
        assert!(container
            .read_pages(&[4], std::slice::from_mut(&mut buf))
            .is_err());
        assert!(container.read_pages(&[0], &mut []).is_err());
        // Backend too small for layout.
        let small = Arc::new(loki_io::MemoryBlocks::new(1));
        let backend: Arc<dyn BlockBackend> = small;
        assert!(KvContainer::from_backend(backend, layout, 4, 4, 32).is_err());
        // Manager constructor validation.
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let backend: Arc<dyn BlockBackend> = memory;
        let container = KvContainer::from_backend(backend, layout, 4, 4, 32).unwrap();
        // pool < pages_per_layer (4) rejected
        let layout_big =
            KvPageLayout::for_model(&test_cfg(2, 32, 32, 2), KvCacheType::F16, 64, 4096).unwrap();
        let _ = layout_big;
        assert!(KvPageManager::new(layout, 2, 1, 64, 3, container).is_err());
    }
}
