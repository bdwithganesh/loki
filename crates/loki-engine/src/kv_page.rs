//! Paged / streamed KV cache geometry, disk container and host page directory.
//!
//! Pure host-side logic (no `wgpu` dependency) for the paged KV cache:
//! - [`KvPageLayout`] derives the page size (a power-of-two number of token
//!   positions) and the byte layout of one `(slot, gpu_layer, position_block)`
//!   page, plus canonical `LOKI-KV1` scatter/gather helpers.
//! - [`KvContainer`] stores logical pages in a `loki-io` container backend:
//!   4 KiB pages use the single-block `IoLink`/`IoBatch` worker pipeline by
//!   default, while larger pages use one multi-block operation (`K` blocks)
//!   per page through the native Windows overlapped/IOCP engine when available
//!   (with a synchronous multi-block fallback); `LOKI_KV_PAGE_IO` selects the
//!   engine explicitly.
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
    IoRequest, Operation, OverlappedCompletion, OverlappedEngine, OverlappedFile,
    OverlappedRequest,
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
/// Blocks of page requests submitted per container I/O batch: 512 x 4 KiB =
/// 2 MiB of page data (`max(1, 512 / blocks_per_page)` pages per chunk).
const CONTAINER_BATCH_BLOCKS: usize = 512;
/// Environment variable selecting the paged KV container disk engine:
/// `auto` (default: `iolink` for 4 KiB pages, `overlapped` multi-block for
/// larger pages), `iolink`, `iocp`/`overlapped`, or `sync`/`sync_fallback`.
/// Unknown non-empty values fail container creation with a clear error.
pub(crate) const KV_PAGE_IO_ENV: &str = "LOKI_KV_PAGE_IO";

/// Disk engine selection for the paged KV [`KvContainer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvContainerEngine {
    /// Default policy: single-block `IoLink`/`IoBatch` worker pipeline for
    /// 4 KiB pages (`blocks_per_page == 1`, where the 32-worker block pipeline
    /// wins 4 KiB read/write IOPS); multi-block `OverlappedFile` (native
    /// Windows IOCP with synchronous fallback) for pages of 2+ blocks.
    Auto,
    /// Force the single-block `IoLink`/`IoBatch` worker pipeline (the previous
    /// container path: `K` single-block 4 KiB requests per page).
    Iolink,
    /// Force multi-block `OverlappedFile` with `OverlappedEngine::Auto`
    /// (native Windows IOCP when available, synchronous `AlignedFile` fallback
    /// on non-Windows or setup failure).
    Overlapped,
    /// Force synchronous multi-block `OverlappedFile`
    /// (`OverlappedEngine::SyncFallback`).
    SyncFallback,
}

impl KvContainerEngine {
    /// Resolve [`Auto`](Self::Auto) for a page with `blocks_per_page` blocks.
    fn resolve(self, blocks_per_page: u32) -> Self {
        match self {
            KvContainerEngine::Auto => match blocks_per_page {
                0 | 1 => KvContainerEngine::Iolink,
                _ => KvContainerEngine::Overlapped,
            },
            other => other,
        }
    }
}

pub(crate) fn parse_container_engine(value: Option<&str>) -> Result<KvContainerEngine, String> {
    let Some(raw) = value else {
        return Ok(KvContainerEngine::Auto);
    };
    let normalized = raw.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" | "auto" => Ok(KvContainerEngine::Auto),
        "iolink" | "io_link" | "io-link" => Ok(KvContainerEngine::Iolink),
        "iocp" | "overlapped" | "overlap" => Ok(KvContainerEngine::Overlapped),
        "sync" | "fallback" | "syncfallback" | "sync_fallback" | "sync-fallback" => {
            Ok(KvContainerEngine::SyncFallback)
        }
        _ => Err(format!(
            "invalid {KV_PAGE_IO_ENV} value '{raw}' (expected auto, iolink, iocp/overlapped, or sync/sync_fallback)"
        )),
    }
}

fn container_engine_from_value(value: Option<&str>) -> Result<KvContainerEngine, EngineError> {
    parse_container_engine(value).map_err(EngineError::KvPaging)
}

fn container_engine_from_env() -> Result<KvContainerEngine, EngineError> {
    container_engine_from_value(std::env::var(KV_PAGE_IO_ENV).ok().as_deref())
}

#[cfg(test)]
static TEST_FAIL_CONTAINER_CREATE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Required backing-file size for a KV container (`logical_pages * page_bytes`,
/// rounded through 4 KiB blocks). Paging bounds GPU residency only; the
/// container is still preallocated for the full logical KV.
pub(crate) fn required_container_bytes(
    layout: &KvPageLayout,
    total_pages: u32,
) -> Result<u64, EngineError> {
    let blocks = u64::from(total_pages)
        .checked_mul(u64::from(layout.blocks_per_page))
        .ok_or_else(|| {
            EngineError::KvPaging(format!(
                "KV page container size overflow ({total_pages} logical pages x {} blocks/page)",
                layout.blocks_per_page
            ))
        })?;
    blocks.checked_mul(BLOCK_SIZE as u64).ok_or_else(|| {
        EngineError::KvPaging(format!(
            "KV page container byte size overflow ({total_pages} logical pages x {} bytes)",
            layout.page_bytes
        ))
    })
}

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

/// Failure from restoring a KV snapshot. `slot_invalidated` is true when the
/// restore mutated/invalidated backend state (for example a paged container
/// write failure); the engine must then clear the slot's cached tokens.
#[derive(Debug)]
pub(crate) struct RestoreKvFailure {
    pub error: EngineError,
    pub slot_invalidated: bool,
}

/// Statistics exposed by `/props` and [`crate::Engine::kv_paging_stats`].
///
/// `poisoned` / `last_error` report a fatal paged transport failure (for
/// example an upload/table failure or a panic observed through the paged I/O
/// mutex); after poisoning, further paged operations return the stored error.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
    pub poisoned: bool,
    pub last_error: Option<String>,
    /// Selected disk container engine name: `"iolink"` (single-block worker
    /// pipeline, Auto for 4 KiB pages), `"iocp"` (native Windows overlapped
    /// multi-block), `"sync-multiblock"` (synchronous multi-block fallback),
    /// or (tests) `"block"`.
    #[serde(default)]
    pub io_engine: Option<String>,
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
///
/// This `.meta` file is diagnostic only: containers are process-local scratch
/// files and are not reopened/validated from this header.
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

/// Backing transport for a [`KvContainer`].
enum ContainerBackend {
    /// File-backed container using `loki-io`'s [`OverlappedFile`]: one
    /// multi-block overlapped read/write per page, submitted as one batch for
    /// a multi-page request. On Windows this is native IOCP
    /// (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`); on other platforms
    /// or with [`OverlappedEngine::SyncFallback`] `OverlappedFile` runs the
    /// same multi-block requests synchronously over `AlignedFile`.
    Overlapped(Arc<OverlappedFile>),
    /// File-backed container using the previous single-block `IoLink` /
    /// `IoBatch` worker pipeline (`K` 4 KiB requests per page through a
    /// 32-worker `IoLink`; selected by `Auto` for 4 KiB pages and by
    /// `LOKI_KV_PAGE_IO=iolink`).
    IoLink(IoLink),
    /// Generic [`BlockBackend`] (tests, in-memory and fault-injection
    /// backends): one multi-block `read_at`/`write_at` per page.
    #[cfg(test)]
    Block(Arc<dyn BlockBackend>),
}

/// Disk container storing logical KV pages as contiguous 4 KiB blocks.
///
/// A logical page is `blocks_per_page` (`K`) contiguous 4 KiB blocks. Two file
/// engines are kept:
///
/// * **Multi-block [`OverlappedFile`]** (`Auto` for `K >= 2`,
///   `LOKI_KV_PAGE_IO=iocp|overlapped`, or `sync`/`sync_fallback` for the
///   synchronous fallback): one multi-block operation of `K` blocks per page.
///   For a multi-page `read_pages`/`write_pages` call, all pages of a batch
///   are submitted together (one `OverlappedRequest` per page through
///   [`OverlappedFile::submit`], keeping every page of the batch in flight on
///   Windows IOCP) and then waited on. Exact-page `AlignedBuffer`s move
///   through the overlapped request/completion and are restored in place
///   before returning, including on error (no bounce copy; the manager's
///   `EnsureScratch` buffers are already page-aligned). Oversized buffers
///   (`> blocks_per_page`) are supported for compatibility by copying the first
///   `page_bytes` through an exact-page staging buffer (`read_pages` also
///   leaves bytes beyond `page_bytes` untouched).
/// * **Single-block [`IoLink`]/[`IoBatch`]** (`Auto` for `K == 1`, i.e. 4 KiB
///   pages, or `LOKI_KV_PAGE_IO=iolink`): the previous container path issues
///   `K` single-block requests per page through `IoLink` worker threads,
///   copying each 4 KiB block into/out of the caller's page buffer. It keeps
///   the 32-worker parallel path that is faster than caller-poll IOCP for
///   4 KiB read/write IOPS and gives write-heavy 16 KiB workloads an explicit
///   recovery option.
pub(crate) struct KvContainer {
    backend: ContainerBackend,
    layout: KvPageLayout,
    total_pages: u32,
    path: PathBuf,
    batch_blocks: usize,
}

fn kv_read_failed(page: u32, request: usize, detail: impl std::fmt::Display) -> EngineError {
    EngineError::KvPaging(format!(
        "KV page read failed at page {page} (request {request}): {detail}"
    ))
}

fn kv_write_failed(page: u32, request: usize, detail: impl std::fmt::Display) -> EngineError {
    EngineError::KvPaging(format!(
        "KV page write failed at page {page} (request {request}): {detail}"
    ))
}

#[cfg(test)]
fn read_chunk_block(
    backend: &dyn BlockBackend,
    pages: &[u32],
    dst: &mut [AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    let page_bytes = k * BLOCK_SIZE;
    for (i, (&page, buf)) in pages.iter().zip(dst.iter_mut()).enumerate() {
        let first_block = u64::from(page) * k as u64;
        if buf.blocks() == k {
            backend
                .read_at(first_block, buf)
                .map_err(|e| kv_read_failed(page, i, e))?;
        } else {
            let mut tmp = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                EngineError::KvPaging(format!("KV page host buffer allocation failed: {e}"))
            })?;
            backend
                .read_at(first_block, &mut tmp)
                .map_err(|e| kv_read_failed(page, i, e))?;
            buf.as_mut_slice()[..page_bytes].copy_from_slice(tmp.as_slice());
        }
    }
    Ok(())
}

#[cfg(test)]
fn write_chunk_block(
    backend: &dyn BlockBackend,
    pages: &[u32],
    src: &[AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    let page_bytes = k * BLOCK_SIZE;
    for (i, (&page, buf)) in pages.iter().zip(src.iter()).enumerate() {
        let first_block = u64::from(page) * k as u64;
        if buf.blocks() == k {
            backend
                .write_at(first_block, buf)
                .map_err(|e| kv_write_failed(page, i, e))?;
        } else {
            let mut tmp = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                EngineError::KvPaging(format!("KV page write buffer allocation failed: {e}"))
            })?;
            tmp.as_mut_slice()
                .copy_from_slice(&buf.as_slice()[..page_bytes]);
            backend
                .write_at(first_block, &tmp)
                .map_err(|e| kv_write_failed(page, i, e))?;
        }
    }
    Ok(())
}

fn read_chunk_iolink(
    link: &mut IoLink,
    pages: &[u32],
    dst: &mut [AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    let mut requests = Vec::with_capacity(pages.len() * k);
    for &page in pages {
        for b in 0..k {
            requests.push(IoRequest::new_zeroed(page as u64 * k as u64 + b as u64));
        }
    }
    let count = requests.len();
    let mut batch = IoBatch::from_requests(requests);
    submit_batch(link, &mut batch, Operation::Read)
        .map_err(|e| EngineError::KvPaging(format!("KV page read submit failed: {e}")))?;
    finish_batch(link, &mut batch, Operation::Read)
        .map_err(|e| EngineError::KvPaging(format!("KV page read failed: {e}")))?;
    for (i, status) in batch.results().iter().take(count).enumerate() {
        if !status.is_success() {
            let page = pages[i / k];
            return Err(kv_read_failed(page, i, status));
        }
    }
    for (local_pi, dst_buf) in dst.iter_mut().enumerate() {
        for b in 0..k {
            let src = batch.items()[local_pi * k + b].buffer.as_slice();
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
    Ok(())
}

fn write_chunk_iolink(
    link: &mut IoLink,
    pages: &[u32],
    src: &[AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    let mut requests = Vec::with_capacity(pages.len() * k);
    for (local_pi, &page) in pages.iter().enumerate() {
        let page_src = src[local_pi].as_slice();
        for b in 0..k {
            let mut block_buf = AlignedBuffer::try_new_blocks(1).map_err(|e| {
                EngineError::KvPaging(format!("KV page write buffer allocation failed: {e}"))
            })?;
            let off = b * BLOCK_SIZE;
            block_buf
                .as_mut_slice()
                .copy_from_slice(&page_src[off..off + BLOCK_SIZE]);
            requests.push(IoRequest::new(page as u64 * k as u64 + b as u64, block_buf));
        }
    }
    let count = requests.len();
    let mut batch = IoBatch::from_requests(requests);
    submit_batch(link, &mut batch, Operation::Write)
        .map_err(|e| EngineError::KvPaging(format!("KV page write submit failed: {e}")))?;
    finish_batch(link, &mut batch, Operation::Write)
        .map_err(|e| EngineError::KvPaging(format!("KV page write failed: {e}")))?;
    for (i, status) in batch.results().iter().take(count).enumerate() {
        if !status.is_success() {
            let page = pages[i / k];
            return Err(kv_write_failed(page, i, status));
        }
    }
    Ok(())
}

/// Restore one moved exact-page slot from its overlapped completion. A missing
/// or wrong-sized completion is replaced with a fresh exact-page buffer so the
/// caller's slice always contains usable page buffers (never an empty
/// placeholder that would permanently break reused scratch); the returned
/// `Err` carries the failure detail for the caller to surface.
fn restore_moved_slot(
    slot: &mut AlignedBuffer,
    restored: Option<AlignedBuffer>,
    k: usize,
) -> Result<(), String> {
    match restored {
        Some(buf) if buf.blocks() == k => {
            *slot = buf;
            Ok(())
        }
        Some(buf) => {
            let got = buf.blocks();
            drop(buf);
            *slot = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                format!(
                    "invalid {got}-block completion (expected {k}) and replacement buffer allocation failed: {e}"
                )
            })?;
            Err(format!(
                "overlapped completion returned a {got}-block buffer, expected {k} blocks"
            ))
        }
        None => {
            *slot = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                format!("missing completion and replacement buffer allocation failed: {e}")
            })?;
            Err("overlapped batch returned no completion for this request".to_string())
        }
    }
}

fn finish_overlapped_read(
    pages: &[u32],
    dst: &mut [AlignedBuffer],
    moved: &[bool],
    completions: Vec<OverlappedCompletion>,
    k: usize,
) -> Result<(), EngineError> {
    let page_bytes = k * BLOCK_SIZE;
    let mut restored: Vec<Option<AlignedBuffer>> = (0..pages.len()).map(|_| None).collect();
    let mut failure: Option<EngineError> = None;
    let mut returned = 0usize;
    for completion in completions {
        let local = completion.index;
        if local >= pages.len() || restored[local].is_some() {
            if failure.is_none() {
                failure = Some(EngineError::KvPaging(format!(
                    "KV page read failed: overlapped batch returned unexpected completion index {local}"
                )));
            }
            continue;
        }
        if !completion.status.is_success() && failure.is_none() {
            failure = Some(kv_read_failed(pages[local], local, &completion.status));
        }
        restored[local] = Some(completion.buffer);
        returned += 1;
    }
    if returned != pages.len() && failure.is_none() {
        failure = Some(EngineError::KvPaging(format!(
            "KV page read failed: overlapped batch returned {returned} of {} completion(s)",
            pages.len()
        )));
    }
    // Always restore every moved buffer into `dst` (even after a failed read).
    // Missing/wrong-size completions are replaced with fresh exact-page buffers
    // and reported; oversized destinations are copied only when the whole
    // chunk succeeded.
    for i in 0..pages.len() {
        if moved[i] {
            if let Err(detail) = restore_moved_slot(&mut dst[i], restored[i].take(), k) {
                if failure.is_none() {
                    failure = Some(kv_read_failed(pages[i], i, detail));
                }
            }
        } else if failure.is_none() {
            match restored[i].take() {
                Some(buf) if buf.blocks() == k && buf.len() == page_bytes => {
                    dst[i].as_mut_slice()[..page_bytes].copy_from_slice(buf.as_slice());
                }
                Some(buf) => {
                    failure = Some(EngineError::KvPaging(format!(
                        "KV page read returned {} bytes for page {} (expected {page_bytes})",
                        buf.len(),
                        pages[i]
                    )));
                }
                None => {
                    failure = Some(kv_read_failed(
                        pages[i],
                        i,
                        "overlapped batch returned no completion for this request",
                    ));
                }
            }
        }
    }
    match failure {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn read_chunk_overlapped(
    file: &OverlappedFile,
    pages: &[u32],
    dst: &mut [AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    // Allocate exact-page staging buffers for oversized destinations before
    // moving any caller buffer, so an allocation failure leaves `dst` intact.
    let mut temps: Vec<Option<AlignedBuffer>> = Vec::with_capacity(pages.len());
    for buf in dst.iter() {
        if buf.blocks() == k {
            temps.push(None);
        } else {
            let tmp = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                EngineError::KvPaging(format!("KV page host buffer allocation failed: {e}"))
            })?;
            temps.push(Some(tmp));
        }
    }
    let mut moved = vec![false; pages.len()];
    let mut requests = Vec::with_capacity(pages.len());
    for (i, (&page, buf)) in pages.iter().zip(dst.iter_mut()).enumerate() {
        let buffer = match temps[i].take() {
            Some(tmp) => tmp,
            None => {
                moved[i] = true;
                std::mem::take(buf)
            }
        };
        requests.push(OverlappedRequest {
            index: i,
            first_block: u64::from(page) * k as u64,
            buffer,
        });
    }
    // All page reads of this chunk are in flight together (on Windows IOCP);
    // `into_completions` waits for every request and returns them sorted by
    // request index.
    let completions = file.submit(Operation::Read, requests).into_completions();
    finish_overlapped_read(pages, dst, &moved, completions, k)
}

fn finish_overlapped_write(
    pages: &[u32],
    src: &mut [AlignedBuffer],
    moved: &[bool],
    completions: Vec<OverlappedCompletion>,
    k: usize,
) -> Result<(), EngineError> {
    let mut restored: Vec<Option<AlignedBuffer>> = (0..pages.len()).map(|_| None).collect();
    let mut failure: Option<EngineError> = None;
    let mut returned = 0usize;
    for completion in completions {
        let local = completion.index;
        if local >= pages.len() || restored[local].is_some() {
            if failure.is_none() {
                failure = Some(EngineError::KvPaging(format!(
                    "KV page write failed: overlapped batch returned unexpected completion index {local}"
                )));
            }
            continue;
        }
        if !completion.status.is_success() && failure.is_none() {
            failure = Some(kv_write_failed(pages[local], local, &completion.status));
        }
        restored[local] = Some(completion.buffer);
        returned += 1;
    }
    if returned != pages.len() && failure.is_none() {
        failure = Some(EngineError::KvPaging(format!(
            "KV page write failed: overlapped batch returned {returned} of {} completion(s)",
            pages.len()
        )));
    }
    // Restore every moved source buffer (replacing a missing/wrong-size
    // completion with a fresh exact-page buffer) even when a write failed.
    for i in 0..pages.len() {
        if moved[i] {
            if let Err(detail) = restore_moved_slot(&mut src[i], restored[i].take(), k) {
                if failure.is_none() {
                    failure = Some(kv_write_failed(pages[i], i, detail));
                }
            }
        }
    }
    match failure {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn write_chunk_overlapped(
    file: &OverlappedFile,
    pages: &[u32],
    src: &mut [AlignedBuffer],
    k: usize,
) -> Result<(), EngineError> {
    let page_bytes = k * BLOCK_SIZE;
    // Exact-page buffers move into the overlapped requests (no copy). Larger
    // buffers are copied into an exact-page staging buffer; all fallible
    // allocations happen before any caller buffer is moved.
    let mut temps: Vec<Option<AlignedBuffer>> = Vec::with_capacity(pages.len());
    for buf in src.iter() {
        if buf.blocks() == k {
            temps.push(None);
        } else {
            let mut tmp = AlignedBuffer::try_new_blocks(k).map_err(|e| {
                EngineError::KvPaging(format!("KV page write buffer allocation failed: {e}"))
            })?;
            tmp.as_mut_slice()
                .copy_from_slice(&buf.as_slice()[..page_bytes]);
            temps.push(Some(tmp));
        }
    }
    let mut moved = vec![false; pages.len()];
    let mut requests = Vec::with_capacity(pages.len());
    for (i, (&page, buf)) in pages.iter().zip(src.iter_mut()).enumerate() {
        let buffer = match temps[i].take() {
            Some(tmp) => tmp,
            None => {
                moved[i] = true;
                std::mem::take(buf)
            }
        };
        requests.push(OverlappedRequest {
            index: i,
            first_block: u64::from(page) * k as u64,
            buffer,
        });
    }
    let completions = file.submit(Operation::Write, requests).into_completions();
    finish_overlapped_write(pages, src, &moved, completions, k)
}

impl KvContainer {
    fn validate_geometry(
        backend_blocks: u64,
        layout: KvPageLayout,
        total_pages: u32,
    ) -> Result<(), EngineError> {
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
        if backend_blocks < total_blocks {
            return Err(EngineError::KvPaging(format!(
                "KV container backend has {backend_blocks} blocks but the layout needs {total_blocks}"
            )));
        }
        Ok(())
    }

    /// Create a container over an arbitrary block backend (for tests,
    /// in-memory and fault-injection backends). Each page transfer is one
    /// multi-block `BlockBackend::read_at`/`write_at` call; `queue_depth` is
    /// validated for API compatibility (the generic backend path is
    /// synchronous per page).
    #[cfg(test)]
    pub fn from_backend(
        backend: Arc<dyn BlockBackend>,
        layout: KvPageLayout,
        total_pages: u32,
        queue_depth: usize,
        batch_blocks: usize,
    ) -> Result<Self, EngineError> {
        Self::validate_geometry(backend.block_count(), layout, total_pages)?;
        if queue_depth == 0 {
            return Err(EngineError::KvPaging(
                "KV container queue depth must be positive".to_string(),
            ));
        }
        let batch_blocks = batch_blocks.max(layout.blocks_per_page as usize).max(1);
        Ok(Self {
            backend: ContainerBackend::Block(backend),
            layout,
            total_pages,
            path: PathBuf::new(),
            batch_blocks,
        })
    }

    /// Create a container over an existing shared [`OverlappedFile`] (file
    /// path engine, including tests and concurrency checks).
    pub(crate) fn from_overlapped(
        file: Arc<OverlappedFile>,
        layout: KvPageLayout,
        total_pages: u32,
        batch_blocks: usize,
    ) -> Result<Self, EngineError> {
        Self::validate_geometry(file.block_count(), layout, total_pages)?;
        let batch_blocks = batch_blocks.max(layout.blocks_per_page as usize).max(1);
        Ok(Self {
            backend: ContainerBackend::Overlapped(file),
            layout,
            total_pages,
            path: PathBuf::new(),
            batch_blocks,
        })
    }

    fn from_iolink_backend(
        backend: Arc<dyn BlockBackend>,
        layout: KvPageLayout,
        total_pages: u32,
        queue_depth: usize,
        batch_blocks: usize,
    ) -> Result<Self, EngineError> {
        Self::validate_geometry(backend.block_count(), layout, total_pages)?;
        if queue_depth == 0 {
            return Err(EngineError::KvPaging(
                "KV container queue depth must be positive".to_string(),
            ));
        }
        let link = IoLink::new(backend, 0, queue_depth)
            .map_err(|e| EngineError::KvPaging(format!("KV page I/O link failed: {e}")))?;
        let batch_blocks = batch_blocks.max(layout.blocks_per_page as usize).max(1);
        Ok(Self {
            backend: ContainerBackend::IoLink(link),
            layout,
            total_pages,
            path: PathBuf::new(),
            batch_blocks,
        })
    }

    fn create_overlapped_data_file(
        path: &Path,
        total_blocks: u64,
        engine: OverlappedEngine,
    ) -> Result<OverlappedFile, String> {
        #[cfg(test)]
        if TEST_FAIL_CONTAINER_CREATE.swap(false, Ordering::Relaxed) {
            // Simulate container creation failing after touching a partial file.
            let _ = std::fs::write(path, b"partial-container");
            return Err("injected container file create/set_len failure".to_string());
        }
        OverlappedFile::create_with_engine(path, total_blocks, engine).map_err(|e| e.to_string())
    }

    fn create_aligned_data_file(path: &Path, total_blocks: u64) -> Result<AlignedFile, String> {
        #[cfg(test)]
        if TEST_FAIL_CONTAINER_CREATE.swap(false, Ordering::Relaxed) {
            // Simulate container creation failing after touching a partial file.
            let _ = std::fs::write(path, b"partial-container");
            return Err("injected container file create/set_len failure".to_string());
        }
        AlignedFile::create(path, total_blocks).map_err(|e| e.to_string())
    }

    /// Create a container data file plus a small `.meta` header file using the
    /// engine selected by `LOKI_KV_PAGE_IO` (`auto` default; `iolink`,
    /// `iocp`/`overlapped`, `sync`/`sync_fallback`; invalid non-empty values
    /// return a `KvPaging` error before touching files).
    ///
    /// `auto` selects `iolink` for 4 KiB pages (`blocks_per_page == 1`) and
    /// multi-block `OverlappedFile` for larger pages.
    ///
    /// The data file is preallocated for the whole logical KV
    /// (`total_pages * page_bytes`), regardless of `--kv-pool-mib`; any
    /// create/write failure removes both `path` and `meta_path`.
    pub fn create_file(
        path: &Path,
        meta_path: &Path,
        layout: KvPageLayout,
        total_pages: u32,
        header: &KvContainerHeader,
    ) -> Result<Self, EngineError> {
        let engine = container_engine_from_env()?;
        Self::create_file_with_engine(path, meta_path, layout, total_pages, header, engine)
    }

    /// Like [`create_file`](Self::create_file) with an explicit disk engine:
    ///
    /// * [`KvContainerEngine::Auto`] — `iolink` for `blocks_per_page == 1`
    ///   (4 KiB pages), multi-block `OverlappedFile` otherwise.
    /// * [`KvContainerEngine::Iolink`] — single-block `IoLink`/`IoBatch`
    ///   worker pipeline (old container path; `AlignedFile` backend).
    /// * [`KvContainerEngine::Overlapped`] — multi-block `OverlappedFile` with
    ///   `OverlappedEngine::Auto` (native Windows IOCP where available,
    ///   synchronous `AlignedFile` fallback elsewhere or on setup failure).
    /// * [`KvContainerEngine::SyncFallback`] — synchronous multi-block
    ///   `OverlappedFile` (`OverlappedEngine::SyncFallback`).
    pub fn create_file_with_engine(
        path: &Path,
        meta_path: &Path,
        layout: KvPageLayout,
        total_pages: u32,
        header: &KvContainerHeader,
        engine: KvContainerEngine,
    ) -> Result<Self, EngineError> {
        if total_pages == 0 {
            return Err(EngineError::KvPaging(
                "KV page container requires at least one logical page".to_string(),
            ));
        }
        let total_blocks = u64::from(total_pages)
            .checked_mul(u64::from(layout.blocks_per_page))
            .ok_or_else(|| {
                EngineError::KvPaging(format!(
                    "KV page container '{}' size overflow ({total_pages} logical pages x {} blocks/page)",
                    path.display(),
                    layout.blocks_per_page
                ))
            })?;
        let required_bytes = required_container_bytes(&layout, total_pages)?;
        let required_gib = required_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let create_error = |e: String| {
            // File creation may have created/partially extended the data file
            // before failing (and meta_path may pre-exist from a failed prior
            // attempt); clean both, ignoring NotFound.
            let _ = std::fs::remove_file(path);
            let _ = std::fs::remove_file(meta_path);
            EngineError::KvPaging(format!(
                "failed to create KV page container '{}' (required size {} bytes = {:.2} GiB for {total_pages} logical pages x {} KiB; ensure the --kv-page-dir has enough free disk space): {e}",
                path.display(),
                required_bytes,
                required_gib,
                layout.page_bytes / 1024
            ))
        };
        let resolved = engine.resolve(layout.blocks_per_page);
        let mut container = match resolved {
            KvContainerEngine::Iolink => {
                let file = match Self::create_aligned_data_file(path, total_blocks) {
                    Ok(file) => file,
                    Err(e) => return Err(create_error(e)),
                };
                let backend: Arc<dyn BlockBackend> = Arc::new(file);
                match Self::from_iolink_backend(
                    backend,
                    layout,
                    total_pages,
                    CONTAINER_QUEUE_DEPTH,
                    CONTAINER_BATCH_BLOCKS,
                ) {
                    Ok(container) => container,
                    Err(e) => {
                        // The backend (and its file handle) has been dropped;
                        // remove both paths so a failed create never leaks.
                        let _ = std::fs::remove_file(path);
                        let _ = std::fs::remove_file(meta_path);
                        return Err(e);
                    }
                }
            }
            KvContainerEngine::Overlapped | KvContainerEngine::SyncFallback => {
                let overlapped_engine = if resolved == KvContainerEngine::SyncFallback {
                    OverlappedEngine::SyncFallback
                } else {
                    OverlappedEngine::Auto
                };
                let file = match Self::create_overlapped_data_file(
                    path,
                    total_blocks,
                    overlapped_engine,
                ) {
                    Ok(file) => file,
                    Err(e) => return Err(create_error(e)),
                };
                match Self::from_overlapped(
                    Arc::new(file),
                    layout,
                    total_pages,
                    CONTAINER_BATCH_BLOCKS,
                ) {
                    Ok(container) => container,
                    Err(e) => {
                        // The backend (and its file handle) has been dropped;
                        // remove both paths so a failed create never leaks.
                        let _ = std::fs::remove_file(path);
                        let _ = std::fs::remove_file(meta_path);
                        return Err(e);
                    }
                }
            }
            KvContainerEngine::Auto => unreachable!("Auto is resolved by layout"),
        };
        container.path = path.to_path_buf();
        let meta = header.encode(&layout, total_pages);
        if let Err(e) = std::fs::write(meta_path, meta) {
            drop(container);
            let _ = std::fs::remove_file(path);
            // The meta write may have created a partial file before failing.
            let _ = std::fs::remove_file(meta_path);
            return Err(EngineError::KvPaging(format!(
                "failed to write KV page meta file '{}' (container '{}' required {} bytes = {:.2} GiB): {e}",
                meta_path.display(),
                path.display(),
                required_bytes,
                required_gib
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

    /// Canonical selected disk engine name exposed via
    /// `KvPagingStats.io_engine`: `"iolink"`, `"iocp"`, `"sync-multiblock"`,
    /// or (test seam) `"block"`.
    pub(crate) fn engine_name(&self) -> &'static str {
        match &self.backend {
            ContainerBackend::IoLink(_) => "iolink",
            ContainerBackend::Overlapped(file) if file.is_native_iocp() => "iocp",
            ContainerBackend::Overlapped(_) => "sync-multiblock",
            #[cfg(test)]
            ContainerBackend::Block(_) => "block",
        }
    }

    #[cfg(test)]
    pub fn is_native_iocp(&self) -> bool {
        matches!(&self.backend, ContainerBackend::Overlapped(file) if file.is_native_iocp())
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
    ///
    /// The whole request is validated before any I/O. Each batch of pages is
    /// dispatched through the selected engine: [`OverlappedFile`] submits
    /// concurrent multi-block page operations (one per page) and waits
    /// (exact-page buffers move through the batch without a copy and are
    /// restored in place), while `IoLink` issues `K` single-block requests per
    /// page through its worker pool and copies each 4 KiB block. Either way
    /// the manager treats page buffers as scratch and keeps its residency
    /// directory untouched on error (a failed overlapped read may have modified
    /// moved buffers in place; a failed write may have written some pages).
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
            let dsts = &mut dst[page_offset..page_offset + chunk_pages.len()];
            match &mut self.backend {
                ContainerBackend::Overlapped(file) => {
                    read_chunk_overlapped(file.as_ref(), chunk_pages, dsts, k)?;
                }
                ContainerBackend::IoLink(link) => {
                    read_chunk_iolink(link, chunk_pages, dsts, k)?;
                }
                #[cfg(test)]
                ContainerBackend::Block(backend) => {
                    read_chunk_block(backend.as_ref(), chunk_pages, dsts, k)?;
                }
            }
        }
        Ok(())
    }

    /// Write `pages` from `src` (one `AlignedBuffer` of at least
    /// `blocks_per_page` blocks per page).
    ///
    /// The whole request is validated before any I/O. Each batch of pages is
    /// dispatched through the selected engine: [`OverlappedFile`] submits
    /// concurrent multi-block page operations (one per page) and waits
    /// (exact-page buffers move through the batch without a copy and are
    /// restored in place), while `IoLink` issues `K` single-block requests per
    /// page. In both cases a partial multi-page write may leave some pages
    /// written when a later page fails; the manager only commits its directory
    /// after `write_pages` returns `Ok`.
    pub fn write_pages(
        &mut self,
        pages: &[u32],
        src: &mut [AlignedBuffer],
    ) -> Result<(), EngineError> {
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
            let srcs = &mut src[page_offset..page_offset + chunk_pages.len()];
            match &mut self.backend {
                ContainerBackend::Overlapped(file) => {
                    write_chunk_overlapped(file.as_ref(), chunk_pages, srcs, k)?;
                }
                ContainerBackend::IoLink(link) => {
                    write_chunk_iolink(link, chunk_pages, srcs, k)?;
                }
                #[cfg(test)]
                ContainerBackend::Block(backend) => {
                    write_chunk_block(backend.as_ref(), chunk_pages, srcs, k)?;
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

/// Reused scratch vectors/buffers for `ensure_layer`. `read_bufs`/`down_bufs`
/// hold page-aligned [`AlignedBuffer`]s of `blocks_per_page` blocks each; the
/// container moves these exact-size buffers through the overlapped batch and
/// returns them here in place (no bounce copy, no container-owned RW pool), so
/// their memory is bounded by peak concurrent pages of one layer ensure and is
/// reused across calls. Test backends and oversized destinations use temporary
/// exact-page buffers that drop before return.
#[derive(Default)]
struct EnsureScratch {
    missing: Vec<u32>,
    read_ids: Vec<u32>,
    read_for_missing: Vec<u32>,
    assigned: Vec<u32>,
    victims_logical: Vec<u32>,
    victims_physical: Vec<u32>,
    dirty_indices: Vec<usize>,
    dirty_logical: Vec<u32>,
    dirty_phys: Vec<u32>,
    entries: Vec<(u32, u32)>,
    read_bufs: Vec<AlignedBuffer>,
    down_bufs: Vec<AlignedBuffer>,
}

fn ensure_host_buffers(
    bufs: &mut Vec<AlignedBuffer>,
    n: usize,
    blocks: usize,
) -> Result<(), EngineError> {
    if bufs.len() < n {
        bufs.try_reserve(n - bufs.len())
            .map_err(|e| EngineError::KvPaging(format!("KV host buffer reserve failed: {e}")))?;
        while bufs.len() < n {
            bufs.push(AlignedBuffer::try_new_blocks(blocks).map_err(|e| {
                EngineError::KvPaging(format!("KV page host allocation failed: {e}"))
            })?);
        }
    }
    // Repair any reusable scratch slot left with the wrong block count (for
    // example an empty placeholder after an I/O failure) instead of handing a
    // mis-sized buffer to the container.
    for buf in bufs.iter_mut().take(n) {
        if buf.blocks() != blocks {
            *buf = AlignedBuffer::try_new_blocks(blocks).map_err(|e| {
                EngineError::KvPaging(format!("KV page host allocation failed: {e}"))
            })?;
        }
    }
    Ok(())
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
    /// Stack of free physical pool slots (O(1) alloc/free).
    free_slots: Vec<u32>,
    /// Per `(slot, gpu_layer)` count of leading resident pages starting at page 0.
    resident_prefix: Vec<u32>,
    scratch: EnsureScratch,
    stats: KvPagingStats,
    poisoned: Option<String>,
    #[cfg(test)]
    test_fail_restore_write: Option<u32>,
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
        let layer_count = slots as usize * gpu_layers as usize;
        let io_engine = Some(container.engine_name().to_string());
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
            free_slots: (0..pool_pages).rev().collect(),
            resident_prefix: vec![0; layer_count],
            scratch: EnsureScratch::default(),
            stats: KvPagingStats {
                pool_pages,
                logical_pages,
                io_engine,
                ..KvPagingStats::default()
            },
            poisoned: None,
            #[cfg(test)]
            test_fail_restore_write: None,
        })
    }

    #[cfg(test)]
    pub fn pages_per_layer(&self) -> u32 {
        self.pages_per_layer
    }

    pub fn stats(&self) -> KvPagingStats {
        let mut s = self.stats.clone();
        s.pages_resident = self.lru_len;
        s.poisoned = self.poisoned.is_some();
        s.last_error = self.poisoned.clone();
        s
    }

    #[cfg(test)]
    pub fn poisoned(&self) -> Option<&str> {
        self.poisoned.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn set_test_fail_restore_write(&mut self, after_layer: Option<u32>) {
        self.test_fail_restore_write = after_layer;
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

    fn note_admitted(&mut self, lid: u32) {
        let ppl = self.pages_per_layer as usize;
        let layer_idx = lid as usize / ppl;
        let rel = (lid as usize % ppl) as u32;
        let base = layer_idx * ppl;
        if rel == self.resident_prefix[layer_idx] {
            let mut next = rel + 1;
            while next < self.pages_per_layer && self.page_slot[base + next as usize] != NONE {
                next += 1;
            }
            self.resident_prefix[layer_idx] = next;
        }
    }

    fn note_evicted(&mut self, lid: u32) {
        let ppl = self.pages_per_layer as usize;
        let layer_idx = lid as usize / ppl;
        let rel = (lid as usize % ppl) as u32;
        if rel < self.resident_prefix[layer_idx] {
            self.resident_prefix[layer_idx] = rel;
        }
    }

    fn poison(&mut self, msg: String) -> EngineError {
        if self.poisoned.is_none() {
            self.poisoned = Some(msg.clone());
        }
        EngineError::KvPaging(msg)
    }

    /// Mark the manager poisoned without replacing an existing error. Used when
    /// a panic unwinds through the owning mutex.
    pub(crate) fn poison_external(&mut self, msg: impl Into<String>) {
        if self.poisoned.is_none() {
            self.poisoned = Some(msg.into());
        }
    }

    #[cfg(test)]
    fn check_invariants(&self) {
        let pp = self.pool_pages as usize;
        let lp = self.page_slot.len();
        assert_eq!(self.slot_page.len(), pp);
        assert_eq!(self.dirty.len(), lp);
        assert_eq!(self.disk_valid.len(), lp);

        let mut free_seen = vec![false; pp];
        for &phys in &self.free_slots {
            assert!((phys as usize) < pp, "free slot {phys} out of range");
            assert!(!free_seen[phys as usize], "duplicate free slot {phys}");
            free_seen[phys as usize] = true;
        }
        for phys in 0..pp {
            assert_eq!(
                free_seen[phys],
                self.slot_page[phys] == NONE,
                "free slot list disagrees with slot_page at physical {phys}"
            );
        }

        let mut resident = 0usize;
        for lid in 0..lp {
            let phys = self.page_slot[lid];
            if phys == NONE {
                assert_eq!(self.prev[lid], NONE, "nonresident logical {lid} has prev");
                assert_eq!(self.next[lid], NONE, "nonresident logical {lid} has next");
            } else {
                assert!((phys as usize) < pp, "logical {lid} maps out of range");
                assert_eq!(
                    self.slot_page[phys as usize], lid as u32,
                    "slot_page disagrees for logical {lid} at physical {phys}"
                );
                resident += 1;
            }
        }
        for phys in 0..pp {
            let lid = self.slot_page[phys];
            if lid != NONE {
                assert!(
                    (lid as usize) < lp,
                    "physical {phys} maps to out-of-range logical {lid}"
                );
                assert_eq!(
                    self.page_slot[lid as usize], phys as u32,
                    "page_slot disagrees for physical {phys} logical {lid}"
                );
            }
        }

        assert_eq!(self.lru_len as usize, resident, "lru_len != resident count");
        let mut seen = vec![false; lp];
        let mut cur = self.lru_head;
        let mut count = 0usize;
        let mut prev = NONE;
        while cur != NONE {
            let idx = cur as usize;
            assert!(idx < lp, "LRU node out of range");
            assert!(!seen[idx], "LRU cycle/duplicate at logical {cur}");
            seen[idx] = true;
            assert_eq!(self.prev[idx], prev, "LRU prev link broken at {cur}");
            assert_ne!(self.page_slot[idx], NONE, "LRU contains nonresident {cur}");
            prev = cur;
            cur = self.next[idx];
            count += 1;
            assert!(count <= lp, "LRU cycle");
        }
        assert_eq!(cur, NONE);
        assert_eq!(self.lru_tail, prev, "LRU tail mismatch");
        assert_eq!(count, resident, "LRU list length != resident count");

        let ppl = self.pages_per_layer as usize;
        for layer_idx in 0..(self.slots as usize * self.gpu_layers as usize) {
            let base = layer_idx * ppl;
            let mut expected = 0u32;
            while (expected as usize) < ppl && self.page_slot[base + expected as usize] != NONE {
                expected += 1;
            }
            assert_eq!(
                self.resident_prefix[layer_idx], expected,
                "resident_prefix mismatch for layer index {layer_idx}"
            );
        }
    }

    fn alloc_host_page(&self) -> Result<AlignedBuffer, EngineError> {
        AlignedBuffer::try_new_blocks(self.layout.blocks_per_page as usize)
            .map_err(|e| EngineError::KvPaging(format!("KV page host allocation failed: {e}")))
    }

    /// Ensure all pages of `layer` needed for positions `0..=last_pos` are
    /// resident in the GPU pool. Missing pages with a valid disk copy are read
    /// from the container and uploaded. Never-written pages skip disk I/O and
    /// are allocated fresh (their pool slot may hold stale bytes, but every
    /// position later read is written by the KV store before attention). Dirty
    /// victims are downloaded and written back before their slots are reused;
    /// clean evictions preserve the victim's prior `disk_valid` state.
    pub fn ensure_layer(
        &mut self,
        io: &mut dyn KvPageIo,
        slot: u32,
        layer: u32,
        last_pos: usize,
    ) -> Result<(), EngineError> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.ensure_layer_inner(&mut scratch, io, slot, layer, last_pos);
        self.scratch = scratch;
        #[cfg(test)]
        if result.is_ok() {
            self.check_invariants();
            self.stats.pages_resident = self.lru_len;
        }
        result
    }

    fn ensure_layer_inner(
        &mut self,
        scratch: &mut EnsureScratch,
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
        let layer_idx = slot_usize * self.gpu_layers as usize + layer_usize;

        // Fast path: all requested pages are known resident in a contiguous
        // prefix. Still touch them in request order so LRU recency stays exact.
        if (self.resident_prefix[layer_idx] as usize) >= page_count {
            for p in 0..page_count {
                let lid = (base + p) as u32;
                self.lru_touch(lid);
            }
            self.stats.page_hits += page_count as u64;
            self.stats.pages_resident = self.lru_len;
            return Ok(());
        }

        let mut hits: u64 = 0;
        let prefix = (self.resident_prefix[layer_idx] as usize).min(page_count);
        hits += prefix as u64;
        scratch.missing.clear();
        for p in prefix..page_count {
            let lid = (base + p) as u32;
            if self.page_slot[lid as usize] == NONE {
                scratch.missing.push(lid);
            } else {
                hits += 1;
            }
        }
        if scratch.missing.is_empty() {
            for p in 0..page_count {
                self.lru_touch((base + p) as u32);
            }
            self.stats.page_hits += hits;
            self.stats.pages_resident = self.lru_len;
            return Ok(());
        }

        // 1) Read disk-backed missing pages into reused host buffers (no state mutated).
        let missing_len = scratch.missing.len();
        scratch.read_ids.clear();
        scratch.read_for_missing.clear();
        scratch.read_for_missing.resize(missing_len, NONE);
        for (mi, &lid) in scratch.missing.iter().enumerate() {
            if self.disk_valid[lid as usize] {
                scratch.read_for_missing[mi] = scratch.read_ids.len() as u32;
                scratch.read_ids.push(lid);
            }
        }
        let read_count = scratch.read_ids.len();
        let blocks = self.layout.blocks_per_page as usize;
        ensure_host_buffers(&mut scratch.read_bufs, read_count, blocks)?;
        if read_count > 0 {
            if let Err(e) = self
                .container
                .read_pages(&scratch.read_ids, &mut scratch.read_bufs[..read_count])
            {
                // Drop the scratch page buffers after a container error: a
                // future ensure rebuilds exact-page buffers in `ensure_host_buffers`.
                scratch.read_bufs.clear();
                return Err(e);
            }
        }

        // 2) Choose physical slots: O(1) free-slot stack first, then LRU victims
        // that are not part of this layer's requested range.
        let used_free = missing_len.min(self.free_slots.len());
        scratch.assigned.clear();
        let free_len = self.free_slots.len();
        for i in 0..used_free {
            scratch.assigned.push(self.free_slots[free_len - 1 - i]);
        }
        let need_victims = missing_len - used_free;
        scratch.victims_logical.clear();
        scratch.victims_physical.clear();
        if need_victims > 0 {
            let req_lo = base as u32;
            let req_hi = (base + page_count) as u32;
            let mut cur = self.lru_tail;
            while scratch.victims_logical.len() < need_victims && cur != NONE {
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
                    scratch.victims_logical.push(lid);
                    scratch.victims_physical.push(phys);
                }
            }
            if scratch.victims_logical.len() < need_victims {
                return Err(EngineError::KvPaging(format!(
                    "KV page manager could not find {need_victims} victim pages (pool {})",
                    self.pool_pages
                )));
            }
            scratch
                .assigned
                .extend_from_slice(&scratch.victims_physical);
        }
        debug_assert_eq!(scratch.assigned.len(), missing_len);
        debug_assert_eq!(scratch.victims_physical.len(), need_victims);

        // 3) Download + write back dirty victims before overwriting any slot.
        scratch.dirty_indices.clear();
        for (vi, &lid) in scratch.victims_logical.iter().enumerate() {
            if self.dirty[lid as usize] {
                scratch.dirty_indices.push(vi);
            }
        }
        let writebacks = scratch.dirty_indices.len() as u64;
        if writebacks > 0 {
            scratch.dirty_logical.clear();
            scratch.dirty_phys.clear();
            for &vi in &scratch.dirty_indices {
                scratch.dirty_logical.push(scratch.victims_logical[vi]);
                scratch.dirty_phys.push(scratch.victims_physical[vi]);
            }
            let dcount = scratch.dirty_phys.len();
            ensure_host_buffers(&mut scratch.down_bufs, dcount, blocks)?;
            io.download(&scratch.dirty_phys, &mut scratch.down_bufs[..dcount])
                .map_err(|e| EngineError::KvPaging(format!("KV victim download failed: {e}")))?;
            if let Err(e) = self
                .container
                .write_pages(&scratch.dirty_logical, &mut scratch.down_bufs[..dcount])
            {
                // Drop the scratch write-back buffers after a container error;
                // the dirty victim stays resident for a clean retry.
                scratch.down_bufs.clear();
                return Err(e);
            }
        }

        // 4) Upload loaded missing pages (fresh pages need no upload).
        if read_count > 0 {
            let mut uploads: Vec<(u32, &[u8])> = Vec::with_capacity(read_count);
            for (mi, _) in scratch.missing.iter().enumerate() {
                let ri = scratch.read_for_missing[mi];
                if ri != NONE {
                    uploads.push((
                        scratch.assigned[mi],
                        scratch.read_bufs[ri as usize].as_slice(),
                    ));
                }
            }
            if let Err(e) = io.upload(&uploads) {
                return Err(self.poison(format!("KV page upload failed: {e}")));
            }
        }

        // 5) Publish page-table entries for reassigned/new logical pages.
        scratch.entries.clear();
        for (mi, &lid) in scratch.missing.iter().enumerate() {
            scratch.entries.push((lid, scratch.assigned[mi]));
        }
        if let Err(e) = io.write_table(&scratch.entries) {
            return Err(self.poison(format!("KV page-table update failed: {e}")));
        }

        // 6) Commit directory/LRU/stats state after all fallible steps succeeded.
        let page_bytes = u64::from(self.layout.page_bytes);
        for (vi, &lid) in scratch.victims_logical.iter().enumerate() {
            let phys = scratch.victims_physical[vi];
            let was_dirty = self.dirty[lid as usize];
            self.lru_remove(lid);
            self.note_evicted(lid);
            self.page_slot[lid as usize] = NONE;
            self.slot_page[phys as usize] = NONE;
            self.dirty[lid as usize] = false;
            // Only a completed write-back makes the disk copy valid. Clean
            // victims keep their previous disk_valid state (false for
            // never-written pages, true for previously persisted ones).
            if was_dirty {
                self.disk_valid[lid as usize] = true;
            }
        }
        if used_free > 0 {
            let new_len = self.free_slots.len() - used_free;
            self.free_slots.truncate(new_len);
        }
        for (mi, &lid) in scratch.missing.iter().enumerate() {
            let phys = scratch.assigned[mi];
            let loaded = scratch.read_for_missing[mi] != NONE;
            self.page_slot[lid as usize] = phys;
            self.slot_page[phys as usize] = lid;
            self.dirty[lid as usize] = false;
            if !loaded {
                self.disk_valid[lid as usize] = false;
            }
            self.lru_push_mru(lid);
            self.note_admitted(lid);
            self.stats.page_loads += 1;
            if loaded {
                self.stats.bytes_read += page_bytes;
            }
        }
        self.stats.evictions += scratch.victims_logical.len() as u64;
        self.stats.writebacks += writebacks;
        self.stats.bytes_written += writebacks * page_bytes;
        self.stats.table_updates += scratch.entries.len() as u64;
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
        #[cfg(test)]
        self.check_invariants();
        Ok(())
    }

    /// Count one streamed per-layer submit in the statistics.
    pub fn note_streamed_submit(&mut self) {
        self.stats.streamed_layer_submits += 1;
    }

    fn invalidate_slot_pages(&mut self, slot: u32) {
        let slot_idx = slot as usize;
        if slot_idx >= self.slots as usize {
            return;
        }
        let layers = self.gpu_layers as usize;
        self.resident_prefix[slot_idx * layers..(slot_idx + 1) * layers].fill(0);
        let start = (slot_idx * self.pages_per_slot as usize) as u32;
        let end = start + self.pages_per_slot;
        for lid in start..end {
            let li = lid as usize;
            if self.page_slot[li] != NONE {
                let phys = self.page_slot[li];
                self.lru_remove(lid);
                self.page_slot[li] = NONE;
                if (phys as usize) < self.slot_page.len() {
                    debug_assert_eq!(self.slot_page[phys as usize], lid);
                    self.slot_page[phys as usize] = NONE;
                    self.free_slots.push(phys);
                }
            }
            self.dirty[li] = false;
            self.disk_valid[li] = false;
        }
        self.stats.pages_resident = self.lru_len;
    }

    /// Validate a snapshot request without mutating state.
    pub(crate) fn validate_snapshot_rows(
        &self,
        slot: u32,
        rows: usize,
    ) -> Result<SnapshotRowsPlan, EngineError> {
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
        let p = self.layout.positions_per_page as usize;
        let pages_used = if rows == 0 { 0 } else { (rows - 1) / p + 1 };
        Ok(SnapshotRowsPlan {
            layer_bytes,
            pages_used,
            total,
        })
    }

    /// Ensure + download one layer of a snapshot. Callers can release the
    /// paged lock between layers and scatter into the output payload outside
    /// the lock.
    pub(crate) fn snapshot_layer_buffers(
        &mut self,
        io: &mut dyn KvPageIo,
        slot: u32,
        rows: usize,
        layer: u32,
    ) -> Result<Vec<AlignedBuffer>, EngineError> {
        let plan = self.validate_snapshot_rows(slot, rows)?;
        if rows == 0 || plan.pages_used == 0 {
            return Ok(Vec::new());
        }
        self.check_slot_layer(slot, layer)?;
        self.ensure_layer(io, slot, layer, rows - 1)?;
        let base = self
            .layout
            .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
        let pages_used = plan.pages_used;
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
        Ok(bufs)
    }

    /// Export rows `0..rows` of `slot` in canonical `LOKI-KV1` GPU-layer layout.
    #[cfg(test)]
    pub fn snapshot_rows(
        &mut self,
        io: &mut dyn KvPageIo,
        slot: u32,
        rows: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let plan = self.validate_snapshot_rows(slot, rows)?;
        if plan.total == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; plan.total];
        for layer in 0..self.gpu_layers {
            let bufs = self.snapshot_layer_buffers(io, slot, rows, layer)?;
            let start = layer as usize * plan.layer_bytes;
            let dst = &mut out[start..start + plan.layer_bytes];
            for (page_idx, buf) in bufs.iter().enumerate() {
                self.layout
                    .scatter_page_to_canonical(page_idx as u32, buf.as_slice(), rows, dst);
            }
        }
        Ok(out)
    }

    /// Validate a restore request without mutating state.
    pub(crate) fn validate_restore_rows(
        &self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<RestoreRowsPlan, EngineError> {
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
        let p = self.layout.positions_per_page as usize;
        let pages_used = if rows == 0 { 0 } else { (rows - 1) / p + 1 };
        Ok(RestoreRowsPlan {
            layer_bytes,
            pages_used,
        })
    }

    /// Invalidate `slot`'s resident pages before writing restored layers.
    /// Callers must have run `validate_restore_rows` first; any failure from
    /// this point on leaves the slot invalidated (caller resets runner pos and
    /// clears cached tokens).
    pub(crate) fn begin_restore(&mut self, slot: u32) -> Result<(), EngineError> {
        self.check_not_poisoned()?;
        if slot >= self.slots {
            return Err(EngineError::KvPaging(format!(
                "KV slot {slot} out of range (have {})",
                self.slots
            )));
        }
        self.invalidate_slot_pages(slot);
        Ok(())
    }

    /// Write one restored layer's page images into the container. On a write
    /// failure the slot is invalidated and the error is returned.
    pub(crate) fn write_restore_layer(
        &mut self,
        slot: u32,
        layer: u32,
        rows: usize,
        bufs: &mut [AlignedBuffer],
    ) -> Result<(), EngineError> {
        self.check_not_poisoned()?;
        self.check_slot_layer(slot, layer)?;
        if rows > self.capacity as usize {
            self.invalidate_slot_pages(slot);
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds paged cache capacity {}",
                self.capacity
            )));
        }
        let p = self.layout.positions_per_page as usize;
        let pages_used = if rows == 0 { 0 } else { (rows - 1) / p + 1 };
        if bufs.len() != pages_used {
            self.invalidate_slot_pages(slot);
            return Err(EngineError::InvalidSnapshot(format!(
                "KV restore layer has {} page buffers, expected {pages_used}",
                bufs.len()
            )));
        }
        #[cfg(test)]
        if self.test_fail_restore_write == Some(layer) {
            self.invalidate_slot_pages(slot);
            return Err(EngineError::KvPaging(
                "injected KV restore write failure".to_string(),
            ));
        }
        if pages_used > 0 {
            let base = self
                .layout
                .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
            let mut page_ids: Vec<u32> = Vec::with_capacity(pages_used);
            for page in 0..pages_used {
                page_ids.push(base + page as u32);
            }
            if let Err(e) = self.container.write_pages(&page_ids, bufs) {
                self.invalidate_slot_pages(slot);
                return Err(e);
            }
            self.stats.bytes_written += page_ids.len() as u64 * u64::from(self.layout.page_bytes);
        }
        Ok(())
    }

    /// Commit a completed restore: restored pages become disk-valid and
    /// resident lazily on the next `ensure_layer`.
    pub(crate) fn finish_restore(&mut self, slot: u32, rows: usize) -> Result<(), EngineError> {
        if let Some(msg) = self.poisoned.clone() {
            self.invalidate_slot_pages(slot);
            return Err(EngineError::KvPaging(format!(
                "KV paging transport failed earlier: {msg}"
            )));
        }
        if slot >= self.slots {
            return Err(EngineError::KvPaging(format!(
                "KV slot {slot} out of range (have {})",
                self.slots
            )));
        }
        if rows > self.capacity as usize {
            self.invalidate_slot_pages(slot);
            return Err(EngineError::InvalidSnapshot(format!(
                "KV snapshot token count {rows} exceeds paged cache capacity {}",
                self.capacity
            )));
        }
        let p = self.layout.positions_per_page as usize;
        let pages_used = if rows == 0 { 0 } else { (rows - 1) / p + 1 };
        for layer in 0..self.gpu_layers {
            let base = self
                .layout
                .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
            for page in 0..pages_used {
                self.disk_valid[(base + page as u32) as usize] = true;
            }
        }
        self.stats.pages_resident = self.lru_len;
        #[cfg(test)]
        self.check_invariants();
        Ok(())
    }

    /// Invalidate a slot after a failed restore, leaving no resident pages and
    /// no disk-valid flags for it.
    pub(crate) fn abort_restore(&mut self, slot: u32) {
        self.invalidate_slot_pages(slot);
    }

    /// Restore canonical GPU-layer payload rows into `slot`, replacing any
    /// resident pages of the slot. Validation errors leave the slot untouched;
    /// a container write failure invalidates the slot's pages and disk-valid
    /// flags (callers must reset the runner position and clear cached tokens).
    #[cfg(test)]
    pub fn restore_rows(
        &mut self,
        slot: u32,
        rows: usize,
        payload: &[u8],
    ) -> Result<(), EngineError> {
        let plan = self.validate_restore_rows(slot, rows, payload)?;
        self.begin_restore(slot)?;
        let run = (|| -> Result<(), EngineError> {
            if rows > 0 {
                let page_bytes = self.layout.page_bytes as usize;
                for layer in 0..self.gpu_layers {
                    let lp = &payload[layer as usize * plan.layer_bytes
                        ..(layer as usize + 1) * plan.layer_bytes];
                    let mut bufs: Vec<AlignedBuffer> = Vec::with_capacity(plan.pages_used);
                    for page in 0..plan.pages_used {
                        let mut buf = self.alloc_host_page()?;
                        buf.fill(0);
                        self.layout.gather_page_from_canonical(
                            page as u32,
                            rows,
                            lp,
                            &mut buf.as_mut_slice()[..page_bytes],
                        );
                        bufs.push(buf);
                    }
                    self.write_restore_layer(slot, layer, rows, &mut bufs)?;
                }
            }
            self.finish_restore(slot, rows)?;
            Ok(())
        })();
        if run.is_err() {
            self.abort_restore(slot);
        }
        #[cfg(test)]
        if run.is_ok() {
            self.check_invariants();
        }
        run
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SnapshotRowsPlan {
    pub layer_bytes: usize,
    pub pages_used: usize,
    pub total: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RestoreRowsPlan {
    pub layer_bytes: usize,
    pub pages_used: usize,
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
        fail_upload_partial: bool,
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
                fail_upload_partial: false,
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
            for (i, &(slot, data)) in uploads.iter().enumerate() {
                if self.fail_upload_partial && i == 1 {
                    return Err("injected partial upload failure".to_string());
                }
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

        // Layer 0, positions 0..15: allocate 1 fresh never-written page (not zeroed), no disk read.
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

        // Ensure layer 1, 2 pages (positions 0..31) -> 2 fresh never-written pages.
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
        // Dirty eviction performed write-back and marked the disk copy valid.
        assert!(mgr.disk_valid[lid0 as usize]);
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
        // Layer 0 all pages are fresh/never-written (clean). Layer 1 needs pages -> evicts clean.
        mgr.ensure_layer(&mut io, 0, 0, 63).unwrap();
        assert_eq!(mgr.stats().writebacks, 0);
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(
            mgr.stats().writebacks,
            0,
            "never-written/clean pages must not be written back"
        );
        assert_eq!(mgr.stats().evictions, 4);
        assert_eq!(mgr.stats().pages_resident, 4);
        // Clean never-written victims must keep disk_valid=false (no write-back).
        let base0 = layout.table_base(0, 0, 4, 2);
        for p in 0..4u32 {
            let lid = (base0 + p) as usize;
            assert_eq!(mgr.page_slot[lid], NONE);
            assert!(
                !mgr.disk_valid[lid],
                "clean victim must not become disk_valid"
            );
        }
        let base1 = layout.table_base(0, 1, 4, 2);
        for p in 0..4u32 {
            assert!(mgr.page_slot[(base1 + p) as usize] != NONE);
        }
        // Re-allocating a clean-evicted never-written page must skip disk I/O
        // and count a fresh page load, not a disk-backed read.
        let loads_before = mgr.stats().page_loads;
        let reads_before = mgr.stats().bytes_read;
        let uploads_before = io.uploads;
        let downloads_before = io.downloads;
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        assert_eq!(mgr.stats().page_loads, loads_before + 1);
        assert_eq!(mgr.stats().bytes_read, reads_before);
        assert_eq!(io.uploads, uploads_before);
        assert_eq!(io.downloads, downloads_before);
        assert!(!mgr.disk_valid[base0 as usize]);
        assert!(mgr.page_slot[base0 as usize] != NONE);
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
        let after = mgr.stats();
        assert!(after.poisoned, "poison must be visible in stats");
        assert!(after.last_error.as_deref().unwrap_or("").contains("upload"));
        let mut counters = after.clone();
        counters.poisoned = false;
        counters.last_error = None;
        assert_eq!(counters, snapshot_stats);
        assert!(mgr.poisoned().is_some());
        io.fail_upload = false;
        // Poisoned manager refuses further work with a clear error.
        let err = mgr.ensure_layer(&mut io, 0, 0, 0).unwrap_err();
        assert!(format!("{err}").contains("failed earlier"));
        // Preserve the original poison reason when external poison is attempted.
        mgr.poison_external("later external poison");
        assert!(mgr.poisoned().unwrap().contains("upload"));
    }

    /// Backend wrapper with toggleable read/write failures and per-call
    /// injection (1-based call index) for mid-batch failure tests.
    struct FaultBackend {
        inner: Arc<dyn BlockBackend>,
        fail_read: AtomicBool,
        fail_write: AtomicBool,
        read_calls: AtomicU64,
        write_calls: AtomicU64,
        fail_read_on_call: AtomicU64,
        fail_write_on_call: AtomicU64,
    }

    impl FaultBackend {
        fn new(inner: Arc<dyn BlockBackend>) -> Self {
            Self {
                inner,
                fail_read: AtomicBool::new(false),
                fail_write: AtomicBool::new(false),
                read_calls: AtomicU64::new(0),
                write_calls: AtomicU64::new(0),
                fail_read_on_call: AtomicU64::new(0),
                fail_write_on_call: AtomicU64::new(0),
            }
        }
    }

    impl BlockBackend for FaultBackend {
        fn block_count(&self) -> u64 {
            self.inner.block_count()
        }
        fn backend_type(&self) -> BackendType {
            BackendType::Other
        }
        fn read_at(&self, first_block: u64, buf: &mut AlignedBuffer) -> BackendResult {
            let call = self.read_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_read.load(Ordering::Relaxed)
                || self.fail_read_on_call.load(Ordering::Relaxed) == call
            {
                return Err(loki_io::BackendError {
                    kind: loki_io::BackendErrorKind::Io,
                    os_code: None,
                    message: format!("injected backend read failure (call {call})"),
                });
            }
            self.inner.read_at(first_block, buf)
        }
        fn write_at(&self, first_block: u64, buf: &AlignedBuffer) -> BackendResult {
            let call = self.write_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_write.load(Ordering::Relaxed)
                || self.fail_write_on_call.load(Ordering::Relaxed) == call
            {
                return Err(loki_io::BackendError {
                    kind: loki_io::BackendErrorKind::Io,
                    os_code: None,
                    message: format!("injected backend write failure (call {call})"),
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
        let fault = Arc::new(FaultBackend::new(memory.clone()));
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
        assert!(
            mgr.scratch.read_bufs.is_empty(),
            "scratch read buffers cleared after container error"
        );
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
    fn manager_table_failure_and_partial_upload_poison() {
        let layout = tiny_layout(KvCacheType::F16, 64);

        // Table write failure after dirty victim writeback: directory/table
        // remain unchanged, manager becomes poisoned and blocks further work.
        let (mut mgr, mut io, _) = manager_with_fake(layout, 3, 1, 64, 4);
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        let lid0 = layout.table_base(0, 0, 4, 3);
        let phys0 = mgr.page_slot[lid0 as usize];
        fill_pattern_page(&mut io.pool[phys0 as usize], 11, layout.page_bytes as usize);
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 0).unwrap();
        let before = mgr.stats();
        let table_before = io.table.clone();
        io.fail_table = true;
        let err = mgr.ensure_layer(&mut io, 0, 1, 63).unwrap_err();
        assert!(format!("{err}").contains("page-table update"));
        let after = mgr.stats();
        assert!(after.poisoned);
        assert!(after
            .last_error
            .as_deref()
            .unwrap_or("")
            .contains("page-table"));
        let mut counters = after.clone();
        counters.poisoned = false;
        counters.last_error = None;
        assert_eq!(counters, before);
        assert_eq!(io.table, table_before);
        assert_eq!(mgr.page_slot[lid0 as usize], phys0);
        assert!(mgr.dirty[lid0 as usize]);
        io.fail_table = false;
        let err = mgr.ensure_layer(&mut io, 0, 1, 63).unwrap_err();
        assert!(format!("{err}").contains("failed earlier"));

        // Partial upload failure (first page copied, second fails) also poisons
        // and never commits directory/table state.
        let (mut mgr, mut io, _) = manager_with_fake(layout, 2, 1, 64, 4);
        let base0 = layout.table_base(0, 0, 4, 2);
        let base1 = layout.table_base(0, 1, 4, 2);
        mgr.ensure_layer(&mut io, 0, 0, 63).unwrap();
        for p in 0..4u32 {
            let phys = mgr.page_slot[(base0 + p) as usize];
            fill_pattern_page(
                &mut io.pool[phys as usize],
                30 + p as u8,
                layout.page_bytes as usize,
            );
        }
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 63).unwrap();
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(mgr.stats().writebacks, 4);
        for p in 0..4u32 {
            assert!(mgr.disk_valid[(base0 + p) as usize]);
        }
        let before = mgr.stats();
        let table_before = io.table.clone();
        io.fail_upload_partial = true;
        let err = mgr.ensure_layer(&mut io, 0, 0, 63).unwrap_err();
        assert!(format!("{err}").contains("upload"));
        let after = mgr.stats();
        assert!(after.poisoned);
        assert!(after.last_error.as_deref().unwrap_or("").contains("upload"));
        let mut counters = after.clone();
        counters.poisoned = false;
        counters.last_error = None;
        assert_eq!(counters, before);
        assert_eq!(io.table, table_before);
        for p in 0..4u32 {
            assert_eq!(mgr.page_slot[(base0 + p) as usize], NONE);
            assert!(mgr.page_slot[(base1 + p) as usize] != NONE);
        }
        io.fail_upload_partial = false;
        let err = mgr.ensure_layer(&mut io, 0, 0, 63).unwrap_err();
        assert!(format!("{err}").contains("failed earlier"));
    }

    #[test]
    fn manager_restore_write_failure_invalidates_slot_midway() {
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            let layout = tiny_layout(kv_type, 64);
            let rows = 37usize; // 3 pages per layer (partial tail)
            let (mut src, mut io_src, _) = manager_with_fake(layout, 3, 1, 64, 8);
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

            // Fail while writing layer 1 (layer 0 was already written): the slot
            // must be invalidated with no resident/disk-valid pages left.
            let (mut dst, mut io_dst, _) = manager_with_fake(layout, 3, 1, 64, 4);
            dst.ensure_layer(&mut io_dst, 0, 0, 15).unwrap();
            dst.set_test_fail_restore_write(Some(1));
            let err = dst.restore_rows(0, rows, &snap).unwrap_err();
            assert!(format!("{err}").contains("injected KV restore write failure"));
            assert_eq!(dst.stats().pages_resident, 0);
            assert!(dst.page_slot.iter().all(|&s| s == NONE));
            assert!(dst.slot_page.iter().all(|&s| s == NONE));
            assert!(dst.disk_valid.iter().all(|&v| !v));
            assert!(dst.dirty.iter().all(|&d| !d));
            assert_eq!(dst.free_slots.len(), 4);
            assert!(dst.stats().bytes_written > 0, "layer 0 write counted");
            // Retry (fault cleared) succeeds and reproduces the snapshot.
            dst.set_test_fail_restore_write(None);
            dst.restore_rows(0, rows, &snap).unwrap();
            assert_eq!(dst.snapshot_rows(&mut io_dst, 0, rows).unwrap(), snap);
        }
    }

    #[test]
    fn container_create_file_cleans_up_partial_files() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let dir = std::env::temp_dir().join(format!(
            "loki_kvpage_cleanup_{}_{}",
            std::process::id(),
            CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let header = KvContainerHeader {
            fingerprint: 0x1122334455667788,
            slots: 1,
            gpu_layers: 2,
            capacity: 64,
            pool_pages: 4,
        };

        // 1) Meta write fails because meta_path is a directory: data file and
        // any partial meta file must be removed.
        let (data_path, meta_path) = unique_container_paths(&dir, 0xF00D);
        std::fs::create_dir(&meta_path).unwrap();
        let err = match KvContainer::create_file(&data_path, &meta_path, layout, 4, &header) {
            Ok(_) => panic!("expected meta write failure"),
            Err(e) => e,
        };
        assert!(format!("{err}").contains("meta file"));
        assert!(!data_path.exists(), "data file leaked after meta failure");
        assert!(
            meta_path.is_dir(),
            "pre-existing meta directory must be preserved"
        );
        std::fs::remove_dir(&meta_path).unwrap();

        // 2) container backend validation failure after the data file is
        // created (mismatched layout): both data and meta paths must be absent.
        let (data_path, meta_path) = unique_container_paths(&dir, 0xBEEF);
        let mut bad_layout = layout;
        bad_layout.blocks_per_page = layout.blocks_per_page + 1;
        let err = match KvContainer::create_file(&data_path, &meta_path, bad_layout, 2, &header) {
            Ok(_) => panic!("expected backend layout failure"),
            Err(e) => e,
        };
        assert!(format!("{err}").contains("page layout"));
        assert!(
            !data_path.exists(),
            "data file leaked after backend failure"
        );
        assert!(
            !meta_path.exists(),
            "meta file leaked after backend failure"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manager_invariants_randomized_parity() {
        #[derive(Clone)]
        struct RefMgr {
            layout: KvPageLayout,
            gpu_layers: u32,
            pages_per_layer: u32,
            pages_per_slot: u32,
            page_slot: Vec<u32>,
            slot_page: Vec<u32>,
            free: Vec<u32>,
            dirty: Vec<bool>,
            disk_valid: Vec<bool>,
            lru: Vec<u32>, // MRU first
            page_loads: u64,
            page_hits: u64,
            evictions: u64,
            writebacks: u64,
            bytes_read: u64,
            bytes_written: u64,
            table_updates: u64,
            content: Vec<Option<Vec<u8>>>,
            disk: Vec<Option<Vec<u8>>>,
        }
        impl RefMgr {
            fn new(
                layout: KvPageLayout,
                gpu_layers: u32,
                slots: u32,
                capacity: usize,
                pool: u32,
            ) -> Self {
                let ppl = layout.pages_per_layer(capacity);
                let pps = ppl * gpu_layers;
                let lp = (pps * slots) as usize;
                Self {
                    layout,
                    gpu_layers,
                    pages_per_layer: ppl,
                    pages_per_slot: pps,
                    page_slot: vec![NONE; lp],
                    slot_page: vec![NONE; pool as usize],
                    free: (0..pool).rev().collect(),
                    dirty: vec![false; lp],
                    disk_valid: vec![false; lp],
                    lru: Vec::new(),
                    page_loads: 0,
                    page_hits: 0,
                    evictions: 0,
                    writebacks: 0,
                    bytes_read: 0,
                    bytes_written: 0,
                    table_updates: 0,
                    content: vec![None; lp],
                    disk: vec![None; lp],
                }
            }
            fn touch(&mut self, lid: u32) {
                if self.lru.first() == Some(&lid) {
                    return;
                }
                if let Some(pos) = self.lru.iter().position(|&x| x == lid) {
                    self.lru.remove(pos);
                }
                self.lru.insert(0, lid);
            }
            fn ensure(&mut self, slot: u32, layer: u32, last_pos: usize) {
                let p = self.layout.positions_per_page as usize;
                let pages_needed = ((last_pos / p + 1) as u32).min(self.pages_per_layer);
                let base =
                    self.layout
                        .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
                let page_count = pages_needed as usize;
                let mut missing: Vec<u32> = Vec::new();
                let mut hits = 0u64;
                for pi in 0..page_count {
                    let lid = base + pi as u32;
                    if self.page_slot[lid as usize] == NONE {
                        missing.push(lid);
                    } else {
                        hits += 1;
                    }
                }
                if missing.is_empty() {
                    for pi in 0..page_count {
                        self.touch(base + pi as u32);
                    }
                    self.page_hits += hits;
                    return;
                }
                let page_bytes = self.layout.page_bytes as usize;
                let loaded: Vec<bool> = missing
                    .iter()
                    .map(|&lid| self.disk_valid[lid as usize])
                    .collect();
                let used_free = missing.len().min(self.free.len());
                let free_len = self.free.len();
                let mut assigned: Vec<u32> = (0..used_free)
                    .map(|i| self.free[free_len - 1 - i])
                    .collect();
                let need_victims = missing.len() - used_free;
                let mut victims_l: Vec<u32> = Vec::new();
                let mut victims_p: Vec<u32> = Vec::new();
                if need_victims > 0 {
                    let req_lo = base;
                    let req_hi = base + page_count as u32;
                    let mut cur = self.lru_tail();
                    while victims_l.len() < need_victims {
                        let lid = cur.expect("not enough victims in reference");
                        cur = self.lru_prev(lid);
                        if lid < req_lo || lid >= req_hi {
                            let phys = self.page_slot[lid as usize];
                            assert_ne!(phys, NONE);
                            victims_l.push(lid);
                            victims_p.push(phys);
                        }
                    }
                    assigned.extend_from_slice(&victims_p);
                }
                for &lid in &victims_l {
                    let li = lid as usize;
                    if self.dirty[li] {
                        self.writebacks += 1;
                        self.bytes_written += page_bytes as u64;
                        let content = self.content[li]
                            .clone()
                            .expect("dirty page must have content");
                        self.disk[li] = Some(content);
                    }
                }
                for (mi, &lid) in missing.iter().enumerate() {
                    let li = lid as usize;
                    if loaded[mi] {
                        self.bytes_read += page_bytes as u64;
                        let disk = self.disk[li]
                            .as_ref()
                            .expect("disk-valid page must have disk content");
                        if self.content[li].is_none() {
                            self.content[li] = Some(disk.clone());
                        }
                    }
                }
                for (vi, &lid) in victims_l.iter().enumerate() {
                    let li = lid as usize;
                    let phys = victims_p[vi];
                    let was_dirty = self.dirty[li];
                    self.lru.retain(|&x| x != lid);
                    self.page_slot[li] = NONE;
                    self.slot_page[phys as usize] = NONE;
                    self.dirty[li] = false;
                    if was_dirty {
                        self.disk_valid[li] = true;
                    }
                }
                self.free.truncate(free_len - used_free);
                for (mi, &lid) in missing.iter().enumerate() {
                    let li = lid as usize;
                    let phys = assigned[mi];
                    self.page_slot[li] = phys;
                    self.slot_page[phys as usize] = lid;
                    self.dirty[li] = false;
                    if !loaded[mi] {
                        self.disk_valid[li] = false;
                    }
                    self.page_loads += 1;
                }
                self.evictions += victims_l.len() as u64;
                self.table_updates += missing.len() as u64;
                self.page_hits += hits;
                // Commit pushes missing MRU (without touching existing hits),
                // then touches all requested pages in ascending order.
                for &lid in &missing {
                    self.lru.insert(0, lid);
                }
                for pi in 0..page_count {
                    self.touch(base + pi as u32);
                }
            }
            fn lru_tail(&self) -> Option<u32> {
                self.lru.last().copied()
            }
            fn lru_prev(&self, lid: u32) -> Option<u32> {
                let pos = self.lru.iter().position(|&x| x == lid)?;
                if pos == 0 {
                    None
                } else {
                    Some(self.lru[pos - 1])
                }
            }
            fn mark_dirty(&mut self, slot: u32, layer: u32, start: usize, end: usize) {
                let p = self.layout.positions_per_page as usize;
                let base =
                    self.layout
                        .table_base(slot, layer, self.pages_per_layer, self.gpu_layers);
                for page in (start / p)..=(end / p) {
                    let lid = (base + page as u32) as usize;
                    assert_ne!(self.page_slot[lid], NONE);
                    self.dirty[lid] = true;
                }
            }
            fn invalidate_slot(&mut self, slot: u32) {
                let start = slot as usize * self.pages_per_slot as usize;
                let end = start + self.pages_per_slot as usize;
                for lid in start..end {
                    if self.page_slot[lid] != NONE {
                        let phys = self.page_slot[lid];
                        self.lru.retain(|&x| x != lid as u32);
                        self.page_slot[lid] = NONE;
                        self.slot_page[phys as usize] = NONE;
                        self.free.push(phys);
                    }
                    self.dirty[lid] = false;
                    self.disk_valid[lid] = false;
                    self.content[lid] = None;
                    self.disk[lid] = None;
                }
            }
        }

        let layout = tiny_layout(KvCacheType::F16, 64);
        let (gpu_layers, slots, capacity, pool) = (3u32, 2u32, 64usize, 6u32);
        let (mut mgr, mut io, _backend) =
            manager_with_fake(layout, gpu_layers, slots, capacity, pool);
        let mut rf = RefMgr::new(layout, gpu_layers, slots, capacity, pool);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let page_bytes = layout.page_bytes as usize;
        let pat = |lid: u32, step: usize, page_bytes: usize| -> Vec<u8> {
            (0..page_bytes)
                .map(|i| {
                    (lid as u8)
                        .wrapping_mul(31)
                        .wrapping_add((i as u8).wrapping_mul(17))
                        .wrapping_add((step as u8).wrapping_mul(7))
                })
                .collect()
        };
        for step in 0..250usize {
            let r = lcg(&mut seed);
            let slot = r % slots;
            let layer = (r >> 8) % gpu_layers;
            let last_pos = match (r >> 16) % 4 {
                0 => 0,
                1 => 15,
                2 => 31,
                _ => 63,
            };
            rf.ensure(slot, layer, last_pos);
            mgr.ensure_layer(&mut io, slot, layer, last_pos).unwrap();
            // Compare mapping/residency/stat counters after ensure.
            assert_eq!(
                mgr.page_slot, rf.page_slot,
                "page_slot mismatch step {step}"
            );
            assert_eq!(
                mgr.slot_page, rf.slot_page,
                "slot_page mismatch step {step}"
            );
            assert_eq!(mgr.dirty, rf.dirty, "dirty mismatch step {step}");
            assert_eq!(
                mgr.disk_valid, rf.disk_valid,
                "disk_valid mismatch step {step}"
            );
            assert_eq!(mgr.free_slots, rf.free, "free slots mismatch step {step}");
            let mut lru = Vec::new();
            let mut cur = mgr.lru_head;
            while cur != NONE {
                lru.push(cur);
                cur = mgr.next[cur as usize];
            }
            assert_eq!(lru, rf.lru, "LRU mismatch step {step}");
            let st = mgr.stats();
            assert_eq!(st.page_loads, rf.page_loads, "loads step {step}");
            assert_eq!(st.page_hits, rf.page_hits, "hits step {step}");
            assert_eq!(st.evictions, rf.evictions, "evictions step {step}");
            assert_eq!(st.writebacks, rf.writebacks, "writebacks step {step}");
            assert_eq!(st.bytes_read, rf.bytes_read, "bytes_read step {step}");
            assert_eq!(
                st.bytes_written, rf.bytes_written,
                "bytes_written step {step}"
            );
            assert_eq!(
                st.table_updates, rf.table_updates,
                "table_updates step {step}"
            );
            assert_eq!(
                st.pages_resident,
                rf.lru.len() as u32,
                "resident step {step}"
            );
            // Verify pool contents of written resident pages.
            for lid in 0..mgr.page_slot.len() {
                if let Some(content) = &rf.content[lid] {
                    let phys = mgr.page_slot[lid];
                    if phys != NONE {
                        assert_eq!(
                            &io.pool[phys as usize], content,
                            "pool content lid {lid} step {step}"
                        );
                    }
                }
            }
            // Mark a random sub-range dirty and update its content.
            let r = lcg(&mut seed);
            let p = layout.positions_per_page as usize;
            let pages_needed = (last_pos / p + 1).min(layout.pages_per_layer(capacity) as usize);
            let p0 = (r as usize % pages_needed) as u32;
            let p1 = p0 + (((r >> 8) as usize) % (pages_needed - p0 as usize)) as u32;
            let start = p0 as usize * p;
            let end = ((p1 as usize + 1) * p - 1).min(last_pos);
            rf.mark_dirty(slot, layer, start, end);
            mgr.mark_dirty_range(&mut io, slot, layer, start, end)
                .unwrap();
            assert_eq!(mgr.dirty, rf.dirty, "dirty after mark step {step}");
            let base = layout.table_base(slot, layer, rf.pages_per_layer, gpu_layers);
            for page in p0..=p1 {
                let lid = base + page;
                let phys = mgr.page_slot[lid as usize];
                let data = pat(lid, step, page_bytes);
                io.pool[phys as usize] = data.clone();
                rf.content[lid as usize] = Some(data);
            }
            if step % 37 == 36 {
                let rslot = (lcg(&mut seed) % slots) as u32;
                rf.invalidate_slot(rslot);
                mgr.invalidate_slot_pages(rslot);
                #[cfg(test)]
                mgr.check_invariants();
                assert_eq!(mgr.page_slot, rf.page_slot);
                assert_eq!(mgr.free_slots, rf.free);
            }
        }
        mgr.check_invariants();
        // Verify disk contents for all disk-valid pages match the reference.
        for lid in 0..mgr.disk_valid.len() {
            if mgr.disk_valid[lid] {
                let expected = rf.disk[lid].as_ref().expect("disk-valid reference content");
                let actual = read_disk_page(&_backend, &layout, lid as u32);
                assert_eq!(&actual, expected, "disk content lid {lid}");
            }
        }
    }

    #[test]
    fn container_required_bytes_and_create_failure_context() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        assert_eq!(layout.page_bytes, 4096);
        assert_eq!(required_container_bytes(&layout, 4).unwrap(), 4 * 4096);
        assert_eq!(
            required_container_bytes(&layout, 8).unwrap(),
            8 * layout.page_bytes as u64
        );
        let dir = std::env::temp_dir().join(format!(
            "loki_kvpage_create_ctx_{}_{}",
            std::process::id(),
            CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let header = KvContainerHeader {
            fingerprint: 0xCAFE,
            slots: 1,
            gpu_layers: 2,
            capacity: 64,
            pool_pages: 4,
        };

        // Simulated container data-file creation failure after touching a
        // partial file:
        // both data and meta paths are removed and the error names the required
        // size (bytes + GiB), path, and disk-space hint.
        let (data_path, meta_path) = unique_container_paths(&dir, 0xCAFE);
        TEST_FAIL_CONTAINER_CREATE.store(true, Ordering::Relaxed);
        let err = match KvContainer::create_file(&data_path, &meta_path, layout, 4, &header) {
            Ok(_) => panic!("expected injected create failure"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        let required = required_container_bytes(&layout, 4).unwrap();
        assert!(
            msg.contains("injected container file create/set_len failure"),
            "{msg}"
        );
        assert!(msg.contains(&format!("{} bytes", required)), "{msg}");
        assert!(msg.contains("GiB"), "{msg}");
        assert!(msg.contains(&data_path.display().to_string()), "{msg}");
        assert!(msg.contains("enough free disk space"), "{msg}");
        assert!(!data_path.exists(), "partial data file leaked");
        assert!(!meta_path.exists(), "meta file leaked");

        // A path that is a directory makes container file creation itself fail;
        // the message still carries required size/path/hint and meta is cleaned.
        let (data_path, meta_path) = unique_container_paths(&dir, 0xCAFF);
        std::fs::create_dir(&data_path).unwrap();
        let err = match KvContainer::create_file(&data_path, &meta_path, layout, 4, &header) {
            Ok(_) => panic!("expected directory path create failure"),
            Err(e) => e,
        };
        let msg = format!("{err}");
        assert!(msg.contains(&format!("{} bytes", required)), "{msg}");
        assert!(msg.contains("GiB"), "{msg}");
        assert!(msg.contains("enough free disk space"), "{msg}");
        assert!(!meta_path.exists(), "meta file leaked");
        std::fs::remove_dir(&data_path).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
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
        let mut sources = [page.clone(), page.clone(), page.clone()];
        container.write_pages(&[1, 4, 7], &mut sources).unwrap();
        assert_eq!(sources[0].as_slice(), page.as_slice());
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

    fn layout_for_page_bytes(page_bytes: u32) -> KvPageLayout {
        let cfg = test_cfg(2, 32, 32, 3);
        let layout =
            KvPageLayout::for_model(&cfg, KvCacheType::F16, 512, page_bytes as usize).unwrap();
        assert_eq!(layout.page_bytes, page_bytes);
        assert_eq!(
            layout.blocks_per_page as usize * BLOCK_SIZE,
            page_bytes as usize
        );
        layout
    }

    fn fill_container_page(buf: &mut AlignedBuffer, page: u32, salt: u8, page_bytes: usize) {
        buf.fill(0);
        for (i, b) in buf.as_mut_slice()[..page_bytes].iter_mut().enumerate() {
            *b = (page as u8)
                .wrapping_mul(53)
                .wrapping_add(salt.wrapping_mul(29))
                .wrapping_add((i as u8).wrapping_mul(7))
                .wrapping_add((i >> 8) as u8);
        }
    }

    fn temp_container_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "loki_kvpage_{tag}_{}_{}",
            std::process::id(),
            CONTAINER_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn container_engine_env_parsing() {
        for auto in [None, Some(""), Some("auto"), Some("AUTO"), Some(" auto ")] {
            assert_eq!(
                parse_container_engine(auto),
                Ok(KvContainerEngine::Auto),
                "{auto:?}"
            );
        }
        for iolink in ["iolink", "IOLINK", " iolink ", "io_link", "io-link"] {
            assert_eq!(
                parse_container_engine(Some(iolink)),
                Ok(KvContainerEngine::Iolink),
                "{iolink:?}"
            );
        }
        for overlapped in ["iocp", "IOCP", "overlapped", "OVERLAP", " iocp "] {
            assert_eq!(
                parse_container_engine(Some(overlapped)),
                Ok(KvContainerEngine::Overlapped),
                "{overlapped:?}"
            );
        }
        for sync in [
            "sync",
            "SYNC",
            " sync ",
            "fallback",
            "syncfallback",
            "sync_fallback",
            "sync-fallback",
            "Sync_Fallback",
        ] {
            assert_eq!(
                parse_container_engine(Some(sync)),
                Ok(KvContainerEngine::SyncFallback),
                "{sync:?}"
            );
        }
        for bad in ["unknown", "auto2", "iolnk", "sync-multi"] {
            let err = parse_container_engine(Some(bad)).unwrap_err();
            assert!(err.contains("LOKI_KV_PAGE_IO"), "{err}");
            assert!(err.contains(bad), "{err}");
            assert!(err.contains("auto"), "{err}");
        }
        // Auto policy: 4 KiB pages (K == 1) use the IoLink worker pipeline,
        // larger pages use multi-block OverlappedFile; explicit engines are
        // never rewritten.
        assert_eq!(
            KvContainerEngine::Auto.resolve(1),
            KvContainerEngine::Iolink
        );
        assert_eq!(
            KvContainerEngine::Auto.resolve(4),
            KvContainerEngine::Overlapped
        );
        assert_eq!(
            KvContainerEngine::Auto.resolve(16),
            KvContainerEngine::Overlapped
        );
        assert_eq!(
            KvContainerEngine::Iolink.resolve(16),
            KvContainerEngine::Iolink
        );
        assert_eq!(
            KvContainerEngine::Overlapped.resolve(1),
            KvContainerEngine::Overlapped
        );
        assert_eq!(
            KvContainerEngine::SyncFallback.resolve(1),
            KvContainerEngine::SyncFallback
        );
        // Pure value-to-EngineError plumbing used by `LOKI_KV_PAGE_IO`.
        assert_eq!(
            container_engine_from_value(Some("sync_fallback")).unwrap(),
            KvContainerEngine::SyncFallback
        );
        assert_eq!(
            container_engine_from_value(Some("iolink")).unwrap(),
            KvContainerEngine::Iolink
        );
        assert_eq!(
            container_engine_from_value(Some("iocp")).unwrap(),
            KvContainerEngine::Overlapped
        );
        assert_eq!(
            container_engine_from_value(None).unwrap(),
            KvContainerEngine::Auto
        );
        match container_engine_from_value(Some("bogus")) {
            Err(EngineError::KvPaging(msg)) => {
                assert!(msg.contains("LOKI_KV_PAGE_IO"), "{msg}");
                assert!(msg.contains("bogus"), "{msg}");
            }
            other => panic!("expected KvPaging error, got {other:?}"),
        }
    }

    #[test]
    fn container_multiblock_roundtrip_page_sizes_and_engines() {
        for page_bytes in [4096u32, 16384, 65536] {
            let layout = layout_for_page_bytes(page_bytes);
            let k = layout.blocks_per_page as usize;
            for engine in [
                KvContainerEngine::Auto,
                KvContainerEngine::Iolink,
                KvContainerEngine::Overlapped,
                KvContainerEngine::SyncFallback,
            ] {
                let dir = temp_container_dir("multi");
                let (data_path, meta_path) = unique_container_paths(&dir, 0x1234_5678);
                let total_pages = 6u32;
                let header = KvContainerHeader {
                    fingerprint: 0x1234_5678,
                    slots: 1,
                    gpu_layers: 2,
                    capacity: 512,
                    pool_pages: 4,
                };
                let mut container = KvContainer::create_file_with_engine(
                    &data_path,
                    &meta_path,
                    layout,
                    total_pages,
                    &header,
                    engine,
                )
                .unwrap();
                let expected_engine = match engine {
                    KvContainerEngine::Iolink => "iolink",
                    KvContainerEngine::SyncFallback => "sync-multiblock",
                    KvContainerEngine::Overlapped => {
                        if container.is_native_iocp() {
                            "iocp"
                        } else {
                            "sync-multiblock"
                        }
                    }
                    KvContainerEngine::Auto => {
                        if k == 1 {
                            "iolink"
                        } else if container.is_native_iocp() {
                            "iocp"
                        } else {
                            // Supported fallback when IOCP setup fails.
                            "sync-multiblock"
                        }
                    }
                };
                assert_eq!(
                    container.engine_name(),
                    expected_engine,
                    "page_bytes {page_bytes} engine {engine:?}"
                );
                assert_eq!(
                    container.is_native_iocp(),
                    expected_engine == "iocp",
                    "is_native_iocp must match engine_name"
                );
                if page_bytes == 4096 && engine == KvContainerEngine::Auto {
                    assert_eq!(
                        container.engine_name(),
                        "iolink",
                        "Auto must restore the IoLink engine for 4 KiB pages"
                    );
                }
                if engine == KvContainerEngine::Iolink || engine == KvContainerEngine::SyncFallback
                {
                    assert!(!container.is_native_iocp());
                }
                if !cfg!(windows) {
                    assert!(!container.is_native_iocp());
                }
                assert_eq!(
                    std::fs::metadata(&data_path).unwrap().len(),
                    total_pages as u64 * page_bytes as u64
                );

                // Write three pages in one multi-page batch, read in another order.
                let pages = [0u32, 2, 5];
                let mut src: Vec<AlignedBuffer> = (0..pages.len())
                    .map(|_| AlignedBuffer::new_blocks(k))
                    .collect();
                for (buf, &page) in src.iter_mut().zip(&pages) {
                    fill_container_page(buf, page, 1, page_bytes as usize);
                }
                let expected: Vec<Vec<u8>> = src.iter().map(|b| b.as_slice().to_vec()).collect();
                container.write_pages(&pages, &mut src).unwrap();
                for buf in &src {
                    assert_eq!(buf.blocks(), k, "write must restore source buffers");
                }
                for (buf, exp) in src.iter().zip(&expected) {
                    assert_eq!(buf.as_slice(), exp.as_slice());
                }
                let mut dst: Vec<AlignedBuffer> = (0..pages.len())
                    .map(|_| AlignedBuffer::new_blocks(k))
                    .collect();
                container.read_pages(&[5, 0, 2], &mut dst).unwrap();
                for buf in &dst {
                    assert_eq!(buf.blocks(), k, "read must return exact page buffers");
                }
                assert_eq!(dst[0].as_slice(), expected[2].as_slice());
                assert_eq!(dst[1].as_slice(), expected[0].as_slice());
                assert_eq!(dst[2].as_slice(), expected[1].as_slice());

                // Adjacent untouched page is still zero (no cross-page block spill).
                let mut mid = AlignedBuffer::new_blocks(k);
                container
                    .read_pages(&[1], std::slice::from_mut(&mut mid))
                    .unwrap();
                assert!(mid.as_slice().iter().all(|&b| b == 0));

                // Overwrite one page and read it back through `read_one`.
                let mut overwrite = vec![AlignedBuffer::new_blocks(k)];
                fill_container_page(&mut overwrite[0], 2, 9, page_bytes as usize);
                let overwrite_expected = overwrite[0].as_slice().to_vec();
                container.write_pages(&[2], &mut overwrite).unwrap();
                let mut one = vec![0u8; page_bytes as usize];
                container.read_one(2, &mut one).unwrap();
                assert_eq!(one, overwrite_expected);

                // Out-of-range page rejects the whole batch before any I/O.
                let mut bad = vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
                fill_container_page(&mut bad[0], 0, 77, page_bytes as usize);
                fill_container_page(&mut bad[1], 0, 78, page_bytes as usize);
                let err = container
                    .write_pages(&[0, total_pages], &mut bad)
                    .unwrap_err();
                assert!(format!("{err}").contains("out of range"), "{err}");
                assert_eq!(bad[0].blocks(), k);
                let mut check0 = AlignedBuffer::new_blocks(k);
                container
                    .read_pages(&[0], std::slice::from_mut(&mut check0))
                    .unwrap();
                assert_eq!(
                    check0.as_slice(),
                    expected[0].as_slice(),
                    "pre-validation failure must not write page 0"
                );

                // Oversized destination: first page_bytes copied, extra block untouched.
                let mut big = AlignedBuffer::new_blocks(k + 1);
                big.as_mut_slice()[page_bytes as usize..].fill(0xA5);
                container
                    .read_pages(&[0], std::slice::from_mut(&mut big))
                    .unwrap();
                assert_eq!(
                    &big.as_slice()[..page_bytes as usize],
                    expected[0].as_slice()
                );
                assert!(big.as_slice()[page_bytes as usize..]
                    .iter()
                    .all(|&b| b == 0xA5));

                // Oversized source: first page_bytes written, buffer restored intact.
                let mut big_src = vec![AlignedBuffer::new_blocks(k + 1)];
                fill_container_page(&mut big_src[0], 3, 5, page_bytes as usize);
                big_src[0].as_mut_slice()[page_bytes as usize..].fill(0x5A);
                let big_expected = big_src[0].as_slice()[..page_bytes as usize].to_vec();
                container.write_pages(&[3], &mut big_src).unwrap();
                assert_eq!(big_src[0].blocks(), k + 1);
                let mut check3 = AlignedBuffer::new_blocks(k);
                container
                    .read_pages(&[3], std::slice::from_mut(&mut check3))
                    .unwrap();
                assert_eq!(check3.as_slice(), big_expected.as_slice());

                drop(container);
                let _ = std::fs::remove_file(&data_path);
                let _ = std::fs::remove_file(&meta_path);
                let _ = std::fs::remove_dir(&dir);
            }
        }
    }

    #[test]
    fn container_overlapped_disjoint_concurrent_threads() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;
        let total_pages = 8u32;
        let dir = temp_container_dir("threads");
        let (data_path, _meta_path) = unique_container_paths(&dir, 0xC0FFEE);
        let file = Arc::new(
            OverlappedFile::create_with_engine(
                &data_path,
                total_pages as u64 * k as u64,
                OverlappedEngine::Auto,
            )
            .unwrap(),
        );
        let iterations = 24u32;
        let handles: Vec<_> = (0..4u32)
            .map(|t| {
                let file = Arc::clone(&file);
                std::thread::spawn(move || {
                    let mut container = KvContainer::from_overlapped(
                        file,
                        layout,
                        total_pages,
                        CONTAINER_BATCH_BLOCKS,
                    )
                    .unwrap();
                    let pages = [2 * t, 2 * t + 1];
                    let mut src = vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
                    let mut dst = vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
                    for iter in 0..iterations {
                        let salt = (iter as u8).wrapping_add((t as u8).wrapping_mul(17));
                        for (buf, &page) in src.iter_mut().zip(&pages) {
                            fill_container_page(buf, page, salt, page_bytes);
                        }
                        let expected: Vec<Vec<u8>> =
                            src.iter().map(|b| b.as_slice().to_vec()).collect();
                        container.write_pages(&pages, &mut src).unwrap();
                        for b in dst.iter_mut() {
                            b.fill(0);
                        }
                        // Reverse page order to vary request indices per call.
                        container
                            .read_pages(&[pages[1], pages[0]], &mut dst)
                            .unwrap();
                        assert_eq!(dst[0].as_slice(), expected[1].as_slice());
                        assert_eq!(dst[1].as_slice(), expected[0].as_slice());
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        // Every page holds the final pattern of its owning thread, with no
        // cross-thread/cross-page interference.
        let mut container =
            KvContainer::from_overlapped(Arc::clone(&file), layout, total_pages, 32).unwrap();
        let pages: Vec<u32> = (0..total_pages).collect();
        let mut got: Vec<AlignedBuffer> = (0..total_pages as usize)
            .map(|_| AlignedBuffer::new_blocks(k))
            .collect();
        container.read_pages(&pages, &mut got).unwrap();
        for t in 0..4u32 {
            let salt = ((iterations - 1) as u8).wrapping_add((t as u8).wrapping_mul(17));
            for local in 0..2u32 {
                let page = 2 * t + local;
                let mut expected = AlignedBuffer::new_blocks(k);
                fill_container_page(&mut expected, page, salt, page_bytes);
                assert_eq!(
                    got[page as usize].as_slice(),
                    expected.as_slice(),
                    "page {page}"
                );
            }
        }
        drop(container);
        drop(file);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn container_overlapped_cancel_and_drop_then_container_works() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;
        let total_pages = 16u32;
        let dir = temp_container_dir("cancel");
        let (data_path, _meta_path) = unique_container_paths(&dir, 0xCAFE_BABE);
        let file = Arc::new(
            OverlappedFile::create_with_engine(
                &data_path,
                total_pages as u64 * k as u64,
                OverlappedEngine::Auto,
            )
            .unwrap(),
        );

        // Cancel a full multi-page batch immediately after submission.
        let requests: Vec<OverlappedRequest> = (0..total_pages as usize)
            .map(|i| {
                let mut buf = AlignedBuffer::new_blocks(k);
                fill_container_page(&mut buf, i as u32, 3, page_bytes);
                OverlappedRequest {
                    index: i,
                    first_block: (i * k) as u64,
                    buffer: buf,
                }
            })
            .collect();
        let mut batch = file.submit(Operation::Write, requests);
        let completions = batch.cancel();
        assert_eq!(completions.len(), total_pages as usize);
        let mut seen = vec![false; total_pages as usize];
        for completion in completions {
            assert!(completion.index < total_pages as usize);
            assert!(
                !seen[completion.index],
                "duplicate completion index {}",
                completion.index
            );
            seen[completion.index] = true;
            assert_eq!(
                completion.buffer.blocks(),
                k,
                "cancelled batch must return its buffer"
            );
            assert!(
                completion.status.is_success() || completion.status.is_error(),
                "unexpected cancelled status: {}",
                completion.status
            );
        }
        assert!(seen.into_iter().all(|s| s));
        drop(batch);

        // Dropping an in-flight multi-page batch must cancel/drain it cleanly.
        let requests: Vec<OverlappedRequest> = (0..total_pages as usize)
            .map(|i| OverlappedRequest {
                index: i,
                first_block: (i * k) as u64,
                buffer: AlignedBuffer::new_blocks(k),
            })
            .collect();
        drop(file.submit(Operation::Read, requests));

        // The shared completion port and file remain fully usable.
        let mut container =
            KvContainer::from_overlapped(Arc::clone(&file), layout, total_pages, 32).unwrap();
        let pages: Vec<u32> = (0..total_pages).collect();
        let mut src: Vec<AlignedBuffer> = (0..total_pages as usize)
            .map(|i| {
                let mut buf = AlignedBuffer::new_blocks(k);
                fill_container_page(&mut buf, i as u32, 41, page_bytes);
                buf
            })
            .collect();
        let expected: Vec<Vec<u8>> = src.iter().map(|b| b.as_slice().to_vec()).collect();
        container.write_pages(&pages, &mut src).unwrap();
        let mut dst: Vec<AlignedBuffer> = (0..total_pages as usize)
            .map(|_| AlignedBuffer::new_blocks(k))
            .collect();
        container.read_pages(&pages, &mut dst).unwrap();
        for (i, (got, exp)) in dst.iter().zip(&expected).enumerate() {
            assert_eq!(got.as_slice(), exp.as_slice(), "page {i}");
        }
        drop(container);
        drop(file);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn container_overlapped_failed_completion_restores_buffers() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;
        let total_pages = 2u32;
        let dir = temp_container_dir("failed_ov");
        let (data_path, _meta_path) = unique_container_paths(&dir, 0xDEAD_BEEF);
        let file = OverlappedFile::create_with_engine(
            &data_path,
            total_pages as u64 * k as u64,
            OverlappedEngine::Auto,
        )
        .unwrap();

        // An out-of-range page makes the overlapped engine complete the request
        // with IoError; the container wrapper must map the status and restore the
        // moved buffer in place instead of losing it.
        let mut src = vec![AlignedBuffer::new_blocks(k)];
        fill_container_page(&mut src[0], 0, 11, page_bytes);
        let src_before = src[0].as_slice().to_vec();
        let err = write_chunk_overlapped(&file, &[total_pages], &mut src, k).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page write failed at page 2"), "{msg}");
        assert_eq!(
            src[0].blocks(),
            k,
            "source buffer must be restored after failed write"
        );
        assert_eq!(
            src[0].as_slice(),
            src_before.as_slice(),
            "failed validation must not alter source bytes"
        );

        let mut dst = vec![AlignedBuffer::new_blocks(k)];
        dst[0].as_mut_slice().fill(0x3C);
        let err = read_chunk_overlapped(&file, &[total_pages], &mut dst, k).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page read failed at page 2"), "{msg}");
        assert_eq!(
            dst[0].blocks(),
            k,
            "destination buffer must be restored after failed read"
        );
        assert!(
            dst[0].as_slice().iter().all(|&b| b == 0x3C),
            "failed validation must not alter destination bytes"
        );

        // Oversized buffer failure path leaves the oversized buffer intact too.
        let mut big = vec![AlignedBuffer::new_blocks(k + 1)];
        big[0].as_mut_slice().fill(0x77);
        let err = read_chunk_overlapped(&file, &[total_pages], &mut big, k).unwrap_err();
        assert!(format!("{err}").contains("KV page read failed at page 2"));
        assert_eq!(big[0].blocks(), k + 1);
        assert!(big[0].as_slice().iter().all(|&b| b == 0x77));

        drop(file);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn container_overlapped_truncated_file_failure_restores_buffers() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;
        let total_pages = 4u32;
        let dir = temp_container_dir("truncated");
        let (data_path, meta_path) = unique_container_paths(&dir, 0x0BAD_F00D);
        let header = KvContainerHeader {
            fingerprint: 0x0BAD_F00D,
            slots: 1,
            gpu_layers: 2,
            capacity: 512,
            pool_pages: 4,
        };
        let mut container =
            KvContainer::create_file(&data_path, &meta_path, layout, total_pages, &header).unwrap();
        let pages: Vec<u32> = (0..total_pages).collect();
        let mut src: Vec<AlignedBuffer> = pages
            .iter()
            .map(|&page| {
                let mut buf = AlignedBuffer::new_blocks(k);
                fill_container_page(&mut buf, page, 21, page_bytes);
                buf
            })
            .collect();
        let expected: Vec<Vec<u8>> = src.iter().map(|b| b.as_slice().to_vec()).collect();
        container.write_pages(&pages, &mut src).unwrap();

        // Shrink the backing file to one page while the container handle is
        // open: reads past the new EOF must fail through per-request IoError.
        let shrink = std::fs::OpenOptions::new()
            .write(true)
            .open(&data_path)
            .unwrap();
        shrink.set_len(page_bytes as u64).unwrap();
        drop(shrink);

        let mut ok = vec![AlignedBuffer::new_blocks(k)];
        container.read_pages(&[0], &mut ok).unwrap();
        assert_eq!(ok[0].as_slice(), expected[0].as_slice());

        let mut dsts: Vec<AlignedBuffer> = (0..2).map(|_| AlignedBuffer::new_blocks(k)).collect();
        let err = container.read_pages(&[2, 3], &mut dsts).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page read failed"), "{msg}");
        for (i, buf) in dsts.iter().enumerate() {
            assert_eq!(
                buf.blocks(),
                k,
                "buffer {i} must be restored after failed overlapped read"
            );
        }

        drop(container);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn container_block_backend_partial_batch_failures_restore_buffers() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;
        let total_pages = 4u32;
        let blocks = total_pages as u64 * k as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let fault = Arc::new(FaultBackend::new(memory));
        let backend: Arc<dyn BlockBackend> = fault.clone();
        let mut container = KvContainer::from_backend(
            backend,
            layout,
            total_pages,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )
        .unwrap();
        let mut src: Vec<AlignedBuffer> = (0..3)
            .map(|page| {
                let mut buf = AlignedBuffer::new_blocks(k);
                fill_container_page(&mut buf, page as u32, 4, page_bytes);
                buf
            })
            .collect();
        let expected: Vec<Vec<u8>> = src.iter().map(|b| b.as_slice().to_vec()).collect();
        container.write_pages(&[0, 1, 2], &mut src).unwrap();

        // Second page read fails mid-batch: buffers stay valid, page 0 and
        // page 1 keep their original disk content.
        fault.read_calls.store(0, Ordering::Relaxed);
        fault.fail_read_on_call.store(2, Ordering::Relaxed);
        let mut dst: Vec<AlignedBuffer> = (0..3).map(|_| AlignedBuffer::new_blocks(k)).collect();
        let err = container.read_pages(&[0, 1, 2], &mut dst).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page read failed at page 1"), "{msg}");
        for buf in &dst {
            assert_eq!(buf.blocks(), k);
        }
        assert_eq!(dst[0].as_slice(), expected[0].as_slice());
        fault.fail_read_on_call.store(0, Ordering::Relaxed);
        let mut dst: Vec<AlignedBuffer> = (0..3).map(|_| AlignedBuffer::new_blocks(k)).collect();
        container.read_pages(&[0, 1, 2], &mut dst).unwrap();
        for (i, buf) in dst.iter().enumerate() {
            assert_eq!(buf.as_slice(), expected[i].as_slice(), "page {i}");
        }

        // Write failure at the second page: every source buffer is returned
        // unchanged (page 0 may have been rewritten with identical bytes).
        fault.write_calls.store(0, Ordering::Relaxed);
        fault.fail_write_on_call.store(2, Ordering::Relaxed);
        let err = container.write_pages(&[0, 1, 2], &mut src).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page write failed at page 1"), "{msg}");
        for (i, buf) in src.iter().enumerate() {
            assert_eq!(buf.blocks(), k);
            assert_eq!(buf.as_slice(), expected[i].as_slice(), "buffer {i}");
        }
        fault.fail_write_on_call.store(0, Ordering::Relaxed);
        let mut after: Vec<AlignedBuffer> = (0..3).map(|_| AlignedBuffer::new_blocks(k)).collect();
        container.read_pages(&[0, 1, 2], &mut after).unwrap();
        for (i, buf) in after.iter().enumerate() {
            assert_eq!(buf.as_slice(), expected[i].as_slice(), "page {i}");
        }
    }

    #[test]
    fn manager_writeback_failure_keeps_victim_dirty_resident_then_retry() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let pages_per_layer = layout.pages_per_layer(64);
        let logical = 2 * pages_per_layer;
        let blocks = logical as u64 * layout.blocks_per_page as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let fault = Arc::new(FaultBackend::new(memory));
        let backend: Arc<dyn BlockBackend> = fault.clone();
        let container = KvContainer::from_backend(
            backend.clone(),
            layout,
            logical,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )
        .unwrap();
        let mut mgr = KvPageManager::new(layout, 2, 1, 64, 4, container).unwrap();
        let mut io = FakeIo::new(4, layout.page_bytes as usize, logical);

        // Layer 0 page 0 resident + dirty; layer 1 needs 4 pages while only 3
        // slots are free, so page 0 is selected as a dirty victim.
        mgr.ensure_layer(&mut io, 0, 0, 0).unwrap();
        let lid0 = layout.table_base(0, 0, pages_per_layer, 2);
        let phys0 = mgr.page_slot[lid0 as usize];
        fill_pattern_page(&mut io.pool[phys0 as usize], 13, layout.page_bytes as usize);
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 0).unwrap();

        let before = mgr.stats();
        let table_before = io.table.clone();
        fault.write_calls.store(0, Ordering::Relaxed);
        fault.fail_write_on_call.store(1, Ordering::Relaxed);
        let err = mgr.ensure_layer(&mut io, 0, 1, 63).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page write failed at page 0"), "{msg}");
        // Retryable container write failure: directory/table/stats untouched,
        // victim stays resident and dirty, manager not poisoned.
        assert_eq!(mgr.stats(), before);
        assert_eq!(io.table, table_before);
        assert_eq!(
            mgr.page_slot[lid0 as usize], phys0,
            "victim must stay resident"
        );
        assert!(
            mgr.dirty[lid0 as usize],
            "victim must stay dirty after failed write-back"
        );
        assert!(
            mgr.poisoned().is_none(),
            "write-back failure must stay retryable"
        );
        assert_eq!(mgr.stats().writebacks, 0);
        assert_eq!(mgr.stats().io_engine.as_deref(), Some("block"));
        assert!(
            mgr.scratch.down_bufs.is_empty(),
            "scratch write-back buffers cleared after container error"
        );

        // Clear the fault and retry: eviction succeeds and writes the pattern.
        fault.fail_write_on_call.store(0, Ordering::Relaxed);
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        assert_eq!(mgr.stats().writebacks, 1);
        assert_eq!(mgr.page_slot[lid0 as usize], NONE);
        assert!(mgr.disk_valid[lid0 as usize]);
        let mut expected = vec![0u8; layout.page_bytes as usize];
        fill_pattern_page(&mut expected, 13, layout.page_bytes as usize);
        let disk0 = read_disk_page(&backend, &layout, lid0);
        assert_eq!(disk0, expected);
    }

    fn expected_engine_name(
        container: &KvContainer,
        engine: KvContainerEngine,
        k: usize,
    ) -> &'static str {
        match engine {
            KvContainerEngine::Iolink => "iolink",
            KvContainerEngine::SyncFallback => "sync-multiblock",
            KvContainerEngine::Overlapped => {
                if container.is_native_iocp() {
                    "iocp"
                } else {
                    "sync-multiblock"
                }
            }
            KvContainerEngine::Auto => {
                if k == 1 {
                    "iolink"
                } else if container.is_native_iocp() {
                    "iocp"
                } else {
                    "sync-multiblock"
                }
            }
        }
    }

    fn exact_page_layout(
        n_head_kv: usize,
        key_len: usize,
        value_len: usize,
        kv_type: KvCacheType,
        capacity: usize,
        target_bytes: usize,
    ) -> KvPageLayout {
        let cfg = test_cfg(n_head_kv, key_len, value_len, 3);
        KvPageLayout::for_model(&cfg, kv_type, capacity, target_bytes).unwrap()
    }

    #[test]
    fn container_nondivisor_page_sizes_roundtrip_file_engines() {
        // 36 KiB = 9 blocks (int8 layout) and 68 KiB = 17 blocks (f16 layout)
        // do not divide the 512-block container batch budget.
        let cases = [
            (
                exact_page_layout(2, 64, 64, KvCacheType::Int8, 128, 36 * 1024),
                36 * 1024u32,
                9usize,
            ),
            (
                exact_page_layout(2, 68, 68, KvCacheType::F16, 128, 68 * 1024),
                68 * 1024u32,
                17usize,
            ),
        ];
        for (layout, page_bytes, k) in cases {
            assert_eq!(layout.page_bytes, page_bytes);
            assert_eq!(layout.blocks_per_page as usize, k);
            let pages_per_batch = (CONTAINER_BATCH_BLOCKS / k).max(1);
            assert_eq!(pages_per_batch, CONTAINER_BATCH_BLOCKS / k);
            let total_pages = (pages_per_batch + 3) as u32;
            for engine in [
                KvContainerEngine::Auto,
                KvContainerEngine::Iolink,
                KvContainerEngine::Overlapped,
                KvContainerEngine::SyncFallback,
            ] {
                let dir = temp_container_dir("nondiv");
                let (data_path, meta_path) = unique_container_paths(&dir, 0x00D1_71A5);
                let header = KvContainerHeader {
                    fingerprint: 0x00D1_71A5,
                    slots: 1,
                    gpu_layers: 2,
                    capacity: 128,
                    pool_pages: 4,
                };
                let mut container = KvContainer::create_file_with_engine(
                    &data_path,
                    &meta_path,
                    layout,
                    total_pages,
                    &header,
                    engine,
                )
                .unwrap();
                assert_eq!(
                    container.engine_name(),
                    expected_engine_name(&container, engine, k),
                    "page_bytes {page_bytes} engine {engine:?}"
                );
                assert_eq!(
                    std::fs::metadata(&data_path).unwrap().len(),
                    u64::from(total_pages) * u64::from(page_bytes)
                );
                let pages: Vec<u32> = (0..total_pages).collect();
                let mut src: Vec<AlignedBuffer> = pages
                    .iter()
                    .map(|&page| {
                        let mut buf = AlignedBuffer::new_blocks(k);
                        fill_container_page(&mut buf, page, 0x30, page_bytes as usize);
                        buf
                    })
                    .collect();
                let expected: Vec<Vec<u8>> = src.iter().map(|b| b.as_slice().to_vec()).collect();
                // One multi-page write/read spans more than one chunk for K=9/17.
                container.write_pages(&pages, &mut src).unwrap();
                for (page, buf) in src.iter().enumerate() {
                    assert_eq!(buf.blocks(), k, "source buffer {page}");
                }
                let mut order = pages.clone();
                let rotate = 7 % order.len();
                order.rotate_left(rotate);
                order.reverse();
                let mut dst: Vec<AlignedBuffer> =
                    order.iter().map(|_| AlignedBuffer::new_blocks(k)).collect();
                container.read_pages(&order, &mut dst).unwrap();
                for (i, &page) in order.iter().enumerate() {
                    assert_eq!(dst[i].blocks(), k, "destination buffer {i}");
                    assert_eq!(
                        dst[i].as_slice(),
                        expected[page as usize].as_slice(),
                        "page {page} engine {engine:?}"
                    );
                }
                let last = total_pages - 1;
                let mut one = vec![0u8; page_bytes as usize];
                container.read_one(last, &mut one).unwrap();
                assert_eq!(one, expected[last as usize]);

                drop(container);
                let _ = std::fs::remove_file(&data_path);
                let _ = std::fs::remove_file(&meta_path);
                let _ = std::fs::remove_dir(&dir);
            }
        }
    }

    #[test]
    fn kv_paging_stats_reports_io_engine_and_serde_default() {
        // 4 KiB Auto container reports the restored IoLink engine via stats/JSON.
        let layout = tiny_layout(KvCacheType::F16, 64);
        let logical = 2 * layout.pages_per_layer(64);
        let dir = temp_container_dir("stats4k");
        let (data_path, meta_path) = unique_container_paths(&dir, 0x57A7);
        let header = KvContainerHeader {
            fingerprint: 0x57A7,
            slots: 1,
            gpu_layers: 2,
            capacity: 64,
            pool_pages: 4,
        };
        let container = KvContainer::create_file_with_engine(
            &data_path,
            &meta_path,
            layout,
            logical,
            &header,
            KvContainerEngine::Auto,
        )
        .unwrap();
        assert_eq!(container.engine_name(), "iolink");
        let mgr = KvPageManager::new(layout, 2, 1, 64, 4, container).unwrap();
        let stats = mgr.stats();
        assert_eq!(stats.io_engine.as_deref(), Some("iolink"));
        assert_eq!(serde_json::to_value(&stats).unwrap()["io_engine"], "iolink");
        drop(mgr);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_dir(&dir);

        // 16 KiB Auto container reports the multi-block Overlapped engine
        // (native IOCP on Windows, synchronous fallback elsewhere/setup fail).
        let layout16 = layout_for_page_bytes(16384);
        let dir = temp_container_dir("stats16k");
        let (data_path, meta_path) = unique_container_paths(&dir, 0x57A8);
        let header = KvContainerHeader {
            fingerprint: 0x57A8,
            slots: 1,
            gpu_layers: 2,
            capacity: 64,
            pool_pages: 2,
        };
        let container = KvContainer::create_file_with_engine(
            &data_path,
            &meta_path,
            layout16,
            2,
            &header,
            KvContainerEngine::Auto,
        )
        .unwrap();
        let expected = container.engine_name();
        assert_eq!(
            expected,
            if container.is_native_iocp() {
                "iocp"
            } else {
                "sync-multiblock"
            }
        );
        let mgr = KvPageManager::new(layout16, 2, 1, 64, 2, container).unwrap();
        assert_eq!(mgr.stats().io_engine.as_deref(), Some(expected));
        assert_eq!(
            serde_json::to_value(mgr.stats()).unwrap()["io_engine"],
            expected
        );
        drop(mgr);
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&meta_path);
        let _ = std::fs::remove_dir(&dir);

        // Missing io_engine in older JSON falls back to None (serde default).
        let mut legacy = serde_json::to_value(KvPagingStats::default()).unwrap();
        assert!(legacy["io_engine"].is_null());
        legacy.as_object_mut().unwrap().remove("io_engine");
        let decoded: KvPagingStats = serde_json::from_value(legacy).unwrap();
        assert_eq!(decoded.io_engine, None);
    }

    #[test]
    fn overlapped_missing_and_wrong_size_completions_restore_valid_buffers() {
        let layout = layout_for_page_bytes(16384);
        let k = layout.blocks_per_page as usize;
        let page_bytes = layout.page_bytes as usize;

        // No completions: every moved slot gets a fresh exact-page buffer.
        let mut dst: Vec<AlignedBuffer> =
            vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
        let err =
            finish_overlapped_read(&[0, 1], &mut dst, &[true, true], Vec::new(), k).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page read failed"), "{msg}");
        for (i, buf) in dst.iter().enumerate() {
            assert_eq!(buf.blocks(), k, "read slot {i} must not stay empty");
        }

        // Partial completion (index 1 only): index 0 is replaced, index 1 keeps
        // the returned buffer bytes.
        let mut returned = AlignedBuffer::new_blocks(k);
        returned.as_mut_slice().fill(0x5A);
        let completion = OverlappedCompletion {
            index: 1,
            buffer: returned,
            bytes_transferred: page_bytes,
            status: loki_io::IoStatus::Success,
        };
        let mut dst2: Vec<AlignedBuffer> =
            vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
        let err = finish_overlapped_read(&[0, 1], &mut dst2, &[true, true], vec![completion], k)
            .unwrap_err();
        assert!(format!("{err}").contains("KV page read failed"));
        assert_eq!(dst2[0].blocks(), k);
        assert_eq!(dst2[1].blocks(), k);
        assert!(dst2[0].as_slice().iter().all(|&b| b == 0));
        assert!(dst2[1].as_slice().iter().all(|&b| b == 0x5A));

        // Wrong-size completion for a moved slot is replaced as well.
        let wrong = AlignedBuffer::new_blocks(k - 1);
        let completion = OverlappedCompletion {
            index: 0,
            buffer: wrong,
            bytes_transferred: 0,
            status: loki_io::IoStatus::Success,
        };
        let mut dst3 = vec![AlignedBuffer::new_blocks(k)];
        let err =
            finish_overlapped_read(&[0], &mut dst3, &[true], vec![completion], k).unwrap_err();
        assert!(format!("{err}").contains("KV page read failed"));
        assert_eq!(dst3[0].blocks(), k);

        // Oversized (non-moved) destination with no completions is untouched.
        let mut big = vec![AlignedBuffer::new_blocks(k + 1)];
        big[0].as_mut_slice().fill(0x11);
        let err = finish_overlapped_read(&[0], &mut big, &[false], Vec::new(), k).unwrap_err();
        assert!(format!("{err}").contains("KV page read failed"));
        assert_eq!(big[0].blocks(), k + 1);
        assert!(big[0].as_slice().iter().all(|&b| b == 0x11));

        // Successful oversized completion copies only the first page_bytes.
        let mut tmp = AlignedBuffer::new_blocks(k);
        tmp.as_mut_slice().fill(0x22);
        let completion = OverlappedCompletion {
            index: 0,
            buffer: tmp,
            bytes_transferred: page_bytes,
            status: loki_io::IoStatus::Success,
        };
        let mut big2 = vec![AlignedBuffer::new_blocks(k + 1)];
        big2[0].as_mut_slice()[page_bytes..].fill(0x44);
        finish_overlapped_read(&[0], &mut big2, &[false], vec![completion], k).unwrap();
        assert!(big2[0].as_slice()[..page_bytes].iter().all(|&b| b == 0x22));
        assert!(big2[0].as_slice()[page_bytes..].iter().all(|&b| b == 0x44));

        // Write path: missing/partial completions restore exact-page buffers.
        let mut src: Vec<AlignedBuffer> =
            vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
        let err =
            finish_overlapped_write(&[0, 1], &mut src, &[true, true], Vec::new(), k).unwrap_err();
        assert!(format!("{err}").contains("KV page write failed"));
        assert_eq!(src.len(), 2);
        for buf in &src {
            assert_eq!(buf.blocks(), k, "write slot must not stay empty");
        }
        let mut ret = AlignedBuffer::new_blocks(k);
        ret.as_mut_slice().fill(0x33);
        let completion = OverlappedCompletion {
            index: 0,
            buffer: ret,
            bytes_transferred: page_bytes,
            status: loki_io::IoStatus::Success,
        };
        let mut src2: Vec<AlignedBuffer> =
            vec![AlignedBuffer::new_blocks(k), AlignedBuffer::new_blocks(k)];
        let err = finish_overlapped_write(&[0, 1], &mut src2, &[true, true], vec![completion], k)
            .unwrap_err();
        assert!(format!("{err}").contains("KV page write failed"));
        for buf in &src2 {
            assert_eq!(buf.blocks(), k);
        }
        assert!(src2[0].as_slice().iter().all(|&b| b == 0x33));
    }

    #[test]
    fn ensure_host_buffers_repairs_mis_sized_scratch_buffers() {
        let mut bufs = vec![
            AlignedBuffer::empty(),
            AlignedBuffer::new_blocks(1),
            AlignedBuffer::new_blocks(4),
        ];
        ensure_host_buffers(&mut bufs, 3, 4).unwrap();
        assert_eq!(bufs.len(), 3);
        assert!(bufs.iter().all(|b| b.blocks() == 4));
        // Valid existing scratch buffers are reused, not reallocated.
        let preserved = bufs[2].as_slice().as_ptr();
        ensure_host_buffers(&mut bufs, 2, 4).unwrap();
        assert_eq!(bufs.len(), 3);
        assert_eq!(bufs[2].as_slice().as_ptr(), preserved);
    }

    #[test]
    fn manager_two_dirty_victims_partial_writeback_failure_retries_both() {
        let layout = tiny_layout(KvCacheType::F16, 64);
        let pages_per_layer = layout.pages_per_layer(64);
        let logical = 2 * pages_per_layer;
        let blocks = logical as u64 * layout.blocks_per_page as u64;
        let memory = Arc::new(loki_io::MemoryBlocks::new(blocks));
        let fault = Arc::new(FaultBackend::new(memory));
        let backend: Arc<dyn BlockBackend> = fault.clone();
        let container = KvContainer::from_backend(
            backend.clone(),
            layout,
            logical,
            CONTAINER_QUEUE_DEPTH,
            CONTAINER_BATCH_BLOCKS,
        )
        .unwrap();
        let mut mgr = KvPageManager::new(layout, 2, 1, 64, 4, container).unwrap();
        let mut io = FakeIo::new(4, layout.page_bytes as usize, logical);

        // Fill and dirty all four layer-0 pages; pool = 4, so loading layer 1
        // must evict and write back all four as dirty victims.
        mgr.ensure_layer(&mut io, 0, 0, 63).unwrap();
        let base0 = layout.table_base(0, 0, pages_per_layer, 2);
        let phys: Vec<u32> = (0..4u32)
            .map(|p| mgr.page_slot[(base0 + p) as usize])
            .collect();
        let mut expected: Vec<Vec<u8>> = Vec::new();
        for p in 0..4u32 {
            fill_pattern_page(
                &mut io.pool[phys[p as usize] as usize],
                40 + p as u8,
                layout.page_bytes as usize,
            );
            expected.push(io.pool[phys[p as usize] as usize].clone());
        }
        mgr.mark_dirty_range(&mut io, 0, 0, 0, 63).unwrap();

        let before = mgr.stats();
        let table_before = io.table.clone();
        fault.write_calls.store(0, Ordering::Relaxed);
        fault.fail_write_on_call.store(2, Ordering::Relaxed);
        let err = mgr.ensure_layer(&mut io, 0, 1, 63).unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("KV page write failed"), "{msg}");
        assert_eq!(
            fault.write_calls.load(Ordering::Relaxed),
            2,
            "first victim wrote, second failed, later victims were not attempted"
        );
        // Partial write-back failure: directory/table/stats untouched, every
        // dirty victim still resident and dirty, no disk_valid bits set.
        assert_eq!(mgr.stats(), before);
        assert_eq!(io.table, table_before);
        for p in 0..4u32 {
            let lid = (base0 + p) as usize;
            assert_eq!(
                mgr.page_slot[lid], phys[p as usize],
                "victim {p} must stay resident"
            );
            assert_eq!(mgr.slot_page[phys[p as usize] as usize], base0 + p);
            assert!(mgr.dirty[lid], "victim {p} must stay dirty");
            assert!(
                !mgr.disk_valid[lid],
                "victim {p} must not become disk-valid"
            );
        }
        assert!(
            mgr.scratch.down_bufs.is_empty(),
            "scratch write-back buffers cleared after container error"
        );
        assert!(mgr.poisoned().is_none());

        // Retry with the fault cleared writes back every victim and commits.
        fault.fail_write_on_call.store(0, Ordering::Relaxed);
        mgr.ensure_layer(&mut io, 0, 1, 63).unwrap();
        let after = mgr.stats();
        assert_eq!(after.writebacks, 4);
        assert_eq!(after.evictions, 4);
        for p in 0..4u32 {
            let lid = base0 + p;
            assert_eq!(mgr.page_slot[lid as usize], NONE);
            assert!(mgr.disk_valid[lid as usize]);
            let disk = read_disk_page(&backend, &layout, lid);
            assert_eq!(disk, expected[p as usize], "disk page {lid}");
        }
    }
}
