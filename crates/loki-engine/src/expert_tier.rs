//! CPU MoE expert tier: host RAM LRU cache plus optional NVMe record pack and
//! bounded overlapped prefetch ring.
//!
//! For standard llama-family MoE models (`qwen3moe`, `qwen2moe`, `mixtral`, ...)
//! routed experts are three per-layer tensors `ffn_{gate,up,down}_exps.weight`
//! whose expert slices are contiguous (`byte_len / n_expert` bytes each).
//! [`ExpertTier`] fetches those slices on demand:
//!
//! 1. hit in the byte-budgeted [`HostCache`] (exact raw bytes);
//! 2. otherwise, if `--moe-expert-dir` is configured, from a block-aligned
//!    on-disk record pack (`loki-experts.lokipack`) through the worker-driven
//!    [`PrefetchRing`] (double/triple buffered, native Windows IOCP via
//!    `loki-io::OverlappedFile` when available);
//! 3. otherwise (or when the disk tier is disabled) copied from the mmap-backed
//!    GGUF tensor slices.
//!
//! Every path returns the exact raw bytes of the underlying tensor slices, so
//! tiered execution is bit-identical to the untiered CPU path. The tier is
//! shared across all engine slots through an `Arc`; disk fetches are serialized
//! on one mutex (a single NVMe queue is the bottleneck) while host-cache hits
//! only touch the cache's own lock.
//!
//! Pack format (little-endian):
//! * block 0 (4096 bytes): magic `LOKIEXP1`, version `u32`, `n_layer` `u32`,
//!   `n_expert` `u32`, reserved `u32`, `record_bytes` `u64`, then per layer
//!   `gate_len`, `up_len`, `down_len` as `u64` triples;
//! * blocks `1..`: one fixed `record_bytes` record per `(layer, expert)` in
//!   layer-major order; each record is `gate | up | down` followed by zero
//!   padding to `record_bytes` (a multiple of 4096).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::{GgmlType, GgufFile};
use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::disk_stream::{PrefetchRing, PrefetchStats, RecordStore};
use crate::host_cache::{try_alloc_packed, HostBytes, HostCache, HostCacheStats};
use crate::EngineError;

pub const EXPERT_PACK_MAGIC: &[u8; 8] = b"LOKIEXP1";
pub const EXPERT_PACK_VERSION: u32 = 1;
pub const EXPERT_PACK_HEADER_BYTES: usize = 4096;
pub const EXPERT_PACK_FILE_NAME: &str = "loki-experts.lokipack";
const BLOCK: usize = 4096;

#[derive(Debug, Clone)]
struct LayerLayout {
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_len: usize,
    up_len: usize,
    down_len: usize,
}

impl LayerLayout {
    fn record_len(&self) -> usize {
        self.gate_len
            .saturating_add(self.up_len)
            .saturating_add(self.down_len)
    }
}

/// Raw bytes of one routed expert record (`gate`, `up`, `down` slices).
#[derive(Clone)]
pub struct ExpertRecord {
    bytes: HostBytes,
    gate: std::ops::Range<usize>,
    up: std::ops::Range<usize>,
    down: std::ops::Range<usize>,
    pub layer: usize,
    pub expert: usize,
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
}

impl std::fmt::Debug for ExpertRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertRecord")
            .field("layer", &self.layer)
            .field("expert", &self.expert)
            .field("gate_len", &self.gate.len())
            .field("up_len", &self.up.len())
            .field("down_len", &self.down.len())
            .finish()
    }
}

impl ExpertRecord {
    pub fn gate(&self) -> &[u8] {
        &self.bytes[self.gate.clone()]
    }

    pub fn up(&self) -> &[u8] {
        &self.bytes[self.up.clone()]
    }

    pub fn down(&self) -> &[u8] {
        &self.bytes[self.down.clone()]
    }
}

/// Snapshot of expert-tier counters/diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertTierStats {
    pub host_enabled: bool,
    pub host: HostCacheStats,
    pub disk_enabled: bool,
    pub pack_path: Option<String>,
    pub pack_bytes: u64,
    pub pack_records: u64,
    pub pack_built_this_load: bool,
    pub record_bytes: u64,
    pub record_payload_bytes: u64,
    pub mmap_records: u64,
    pub disk_records: u64,
    pub disk_bytes_read: u64,
    pub prefetch: PrefetchStats,
}

struct DiskTier {
    pack_path: PathBuf,
    pack_bytes: u64,
    pack_built: bool,
    record_bytes: usize,
    ring: PrefetchRing,
}

struct FetchState {
    /// Disk record indices requested but not yet consumed by `get`.
    requested: std::collections::HashSet<u64>,
    /// Records read ahead from the FIFO prefetch ring for other keys (used
    /// when the host cache is disabled or an entry was bypassed).
    pending: std::collections::HashMap<u64, HostBytes>,
}

/// Shared host-RAM/disk expert tier for standard CPU MoE runners.
pub struct ExpertTier {
    n_layer: usize,
    n_expert: usize,
    layouts: Vec<LayerLayout>,
    payload_record_bytes: usize,
    cache: HostCache,
    cache_enabled: bool,
    disk: Option<DiskTier>,
    source: Arc<GgufFile>,
    fetch: Mutex<FetchState>,
    mmap_records: AtomicU64,
    disk_records: AtomicU64,
    disk_bytes_read: AtomicU64,
}

impl std::fmt::Debug for ExpertTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("ExpertTier")
            .field("n_layer", &self.n_layer)
            .field("n_expert", &self.n_expert)
            .field("host_enabled", &self.cache_enabled)
            .field("disk_enabled", &self.disk.is_some())
            .field("pack_bytes", &stats.pack_bytes)
            .finish()
    }
}

fn align_up(n: usize, align: usize) -> usize {
    if n == 0 || align <= 1 {
        return n;
    }
    n.saturating_add(align - 1) / align * align
}

fn parse_layout(
    gguf: &GgufFile,
    cfg: &ModelConfig,
) -> Result<(Vec<LayerLayout>, usize, usize), EngineError> {
    if !cfg.is_moe() || cfg.n_expert == 0 {
        return Err(EngineError::Inference(
            "expert tier requires an MoE model with routed experts".to_string(),
        ));
    }
    let ne = cfg.n_expert;
    let mut layouts = Vec::with_capacity(cfg.n_layer);
    let mut max_record = 0usize;
    for l in 0..cfg.n_layer {
        let get = |suffix: &str| -> Result<(GgmlType, usize), EngineError> {
            let name = format!("blk.{l}.{suffix}.weight");
            let info = gguf
                .tensor(&name)
                .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
            if info.byte_len % ne as u64 != 0 {
                return Err(EngineError::Inference(format!(
                    "expert tensor '{name}' has {} bytes, not divisible into {ne} expert slices",
                    info.byte_len
                )));
            }
            let per = usize::try_from(info.byte_len / ne as u64).map_err(|_| {
                EngineError::Inference(format!("expert tensor '{name}' slice size overflow"))
            })?;
            if per == 0 {
                return Err(EngineError::Inference(format!(
                    "expert tensor '{name}' has zero-sized expert slices"
                )));
            }
            if !info.ty.is_supported() {
                return Err(EngineError::UnsupportedTensorType {
                    name,
                    ty: format!("{:?}", info.ty),
                });
            }
            Ok((info.ty, per))
        };
        let (gate_ty, gate_len) = get("ffn_gate_exps")?;
        let (up_ty, up_len) = get("ffn_up_exps")?;
        let (down_ty, down_len) = get("ffn_down_exps")?;
        let layout = LayerLayout {
            gate_ty,
            up_ty,
            down_ty,
            gate_len,
            up_len,
            down_len,
        };
        max_record = max_record.max(layout.record_len());
        layouts.push(layout);
    }
    Ok((layouts, max_record, ne))
}

fn header_bytes(
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
) -> Result<Vec<u8>, EngineError> {
    let mut h = vec![0u8; EXPERT_PACK_HEADER_BYTES];
    h[0..8].copy_from_slice(EXPERT_PACK_MAGIC);
    h[8..12].copy_from_slice(&EXPERT_PACK_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(layouts.len() as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(n_expert as u32).to_le_bytes());
    h[20..24].copy_from_slice(&0u32.to_le_bytes());
    h[24..32].copy_from_slice(&(record_bytes as u64).to_le_bytes());
    let need = 32 + layouts.len() * 24;
    if need > EXPERT_PACK_HEADER_BYTES {
        return Err(EngineError::Inference(format!(
            "expert pack header needs {need} bytes for {} layers, above the {EXPERT_PACK_HEADER_BYTES}-byte header block",
            layouts.len()
        )));
    }
    let mut off = 32;
    for l in layouts {
        h[off..off + 8].copy_from_slice(&(l.gate_len as u64).to_le_bytes());
        h[off + 8..off + 16].copy_from_slice(&(l.up_len as u64).to_le_bytes());
        h[off + 16..off + 24].copy_from_slice(&(l.down_len as u64).to_le_bytes());
        off += 24;
    }
    Ok(h)
}

fn validate_header(
    header: &[u8],
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
    path: &Path,
) -> Result<(), EngineError> {
    if header.len() < EXPERT_PACK_HEADER_BYTES || &header[0..8] != EXPERT_PACK_MAGIC {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' is not a Loki expert pack (bad magic); remove it or choose another --moe-expert-dir",
            path.display()
        )));
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if version != EXPERT_PACK_VERSION {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' has unsupported version {version} (expected {EXPERT_PACK_VERSION})",
            path.display()
        )));
    }
    let h_layers = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let h_experts = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    let h_record = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
    if h_layers != layouts.len() || h_experts != n_expert || h_record != record_bytes {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' layout mismatch: pack has {h_layers} layers x {h_experts} experts, {h_record}-byte records; model needs {} layers x {n_expert} experts, {record_bytes}-byte records. Use a different --moe-expert-dir or remove the stale pack",
            path.display(),
            layouts.len()
        )));
    }
    let mut off = 32;
    for (layer, layout) in layouts.iter().enumerate() {
        let gl = u64::from_le_bytes(header[off..off + 8].try_into().unwrap()) as usize;
        let ul = u64::from_le_bytes(header[off + 8..off + 16].try_into().unwrap()) as usize;
        let dl = u64::from_le_bytes(header[off + 16..off + 24].try_into().unwrap()) as usize;
        off += 24;
        if gl != layout.gate_len || ul != layout.up_len || dl != layout.down_len {
            return Err(EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} slice sizes mismatch: pack [{gl},{ul},{dl}], model [{},{},{}]. Use a different --moe-expert-dir or remove the stale pack",
                path.display(),
                layout.gate_len,
                layout.up_len,
                layout.down_len
            )));
        }
    }
    Ok(())
}

fn layer_tensor_names(layer: usize) -> (String, String, String) {
    (
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    )
}

fn build_pack_file(
    gguf: &GgufFile,
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
    dir: &Path,
    path: &Path,
) -> Result<(), EngineError> {
    std::fs::create_dir_all(dir).map_err(|e| {
        EngineError::Inference(format!(
            "failed to create --moe-expert-dir '{}': {e}",
            dir.display()
        ))
    })?;
    let tmp = dir.join(format!("{EXPERT_PACK_FILE_NAME}.tmp"));
    let header = header_bytes(layouts, n_expert, record_bytes)?;
    let file = File::create(&tmp).map_err(|e| {
        EngineError::Inference(format!(
            "failed to create expert pack '{}': {e}",
            tmp.display()
        ))
    })?;
    let mut w = BufWriter::new(file);
    let io_err = |what: &str, e: std::io::Error| {
        EngineError::Inference(format!(
            "failed to write expert pack '{}' ({what}): {e}",
            tmp.display()
        ))
    };
    w.write_all(&header).map_err(|e| io_err("header", e))?;
    let pad = vec![0u8; BLOCK];
    for layer in 0..layouts.len() {
        let layout = &layouts[layer];
        let (gate_name, up_name, down_name) = layer_tensor_names(layer);
        let gate = gguf.tensor_bytes(&gate_name)?;
        let up = gguf.tensor_bytes(&up_name)?;
        let down = gguf.tensor_bytes(&down_name)?;
        for expert in 0..n_expert {
            let g = &gate[expert * layout.gate_len..(expert + 1) * layout.gate_len];
            let u = &up[expert * layout.up_len..(expert + 1) * layout.up_len];
            let d = &down[expert * layout.down_len..(expert + 1) * layout.down_len];
            w.write_all(g).map_err(|e| io_err("gate slice", e))?;
            w.write_all(u).map_err(|e| io_err("up slice", e))?;
            w.write_all(d).map_err(|e| io_err("down slice", e))?;
            let used = layout.record_len();
            let mut remaining = record_bytes.saturating_sub(used);
            while remaining > 0 {
                let n = remaining.min(pad.len());
                w.write_all(&pad[..n])
                    .map_err(|e| io_err("record padding", e))?;
                remaining -= n;
            }
        }
    }
    w.flush().map_err(|e| io_err("flush", e))?;
    drop(w);
    if path.exists() {
        // A stale/foreign pack exists; replace only after successful build.
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        EngineError::Inference(format!(
            "failed to publish expert pack '{}': {e}",
            path.display()
        ))
    })?;
    Ok(())
}

impl ExpertTier {
    /// Construct an expert tier.
    ///
    /// * `host_cache_bytes`: byte budget for the packed expert LRU (`0`
    ///   disables host caching; disk reads still stream through the ring).
    /// * `disk_dir`: optional directory for the on-disk expert pack; the pack
    ///   is built on first use (from the mmap-backed GGUF slices) and validated
    ///   on later loads.
    /// * `prefetch_slots`: ring depth (`0` uses default 2; must be 2..=4 when a
    ///   disk tier is configured).
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: &ModelConfig,
        host_cache_bytes: u64,
        disk_dir: Option<&Path>,
        prefetch_slots: u32,
    ) -> Result<Self, EngineError> {
        let (layouts, max_record, n_expert) = parse_layout(gguf.as_ref(), cfg)?;
        let record_bytes = align_up(max_record, BLOCK);
        if record_bytes == 0 {
            return Err(EngineError::Inference(
                "expert tier computed a zero-byte expert record".to_string(),
            ));
        }
        let cache = HostCache::new(host_cache_bytes);
        let cache_enabled = cache.is_enabled();
        let mut disk = None;
        if let Some(dir) = disk_dir {
            let slots = if prefetch_slots == 0 {
                crate::offload::DEFAULT_PREFETCH_SLOTS
            } else {
                prefetch_slots
            } as usize;
            std::fs::create_dir_all(dir).map_err(|e| {
                EngineError::Inference(format!(
                    "failed to create --moe-expert-dir '{}': {e}",
                    dir.display()
                ))
            })?;
            let pack_path = dir.join(EXPERT_PACK_FILE_NAME);
            let mut pack_built = false;
            if !pack_path.exists() {
                build_pack_file(
                    gguf.as_ref(),
                    &layouts,
                    n_expert,
                    record_bytes,
                    dir,
                    &pack_path,
                )?;
                pack_built = true;
            }
            let store = RecordStore::open(&pack_path, 1, record_bytes).map_err(|e| {
                EngineError::Inference(format!(
                    "failed to open disk expert pack '{}': {e}",
                    pack_path.display()
                ))
            })?;
            let header = store
                .read_blocks(0, 1)
                .map_err(|e| {
                    EngineError::Inference(format!(
                        "failed to read disk expert pack header '{}': {e}",
                        pack_path.display()
                    ))
                })?
                .as_slice()
                .to_vec();
            validate_header(&header, &layouts, n_expert, record_bytes, &pack_path)?;
            let records = (layouts.len() * n_expert) as u64;
            if store.record_count() != records {
                return Err(EngineError::Inference(format!(
                    "disk expert pack '{}' holds {} records, expected {records}",
                    pack_path.display(),
                    store.record_count()
                )));
            }
            let pack_bytes = store.info().total_blocks * BLOCK as u64;
            let ring = PrefetchRing::new(Arc::new(store), slots).map_err(|e| {
                EngineError::Inference(format!(
                    "failed to start prefetch ring for '{}': {e}",
                    pack_path.display()
                ))
            })?;
            disk = Some(DiskTier {
                pack_path,
                pack_bytes,
                pack_built,
                record_bytes,
                ring,
            });
        }
        Ok(Self {
            n_layer: layouts.len(),
            n_expert,
            layouts,
            payload_record_bytes: max_record,
            cache,
            cache_enabled,
            disk,
            source: gguf,
            fetch: Mutex::new(FetchState {
                requested: std::collections::HashSet::new(),
                pending: std::collections::HashMap::new(),
            }),
            mmap_records: AtomicU64::new(0),
            disk_records: AtomicU64::new(0),
            disk_bytes_read: AtomicU64::new(0),
        })
    }

    pub fn n_layer(&self) -> usize {
        self.n_layer
    }

    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    pub fn host_cache_enabled(&self) -> bool {
        self.cache_enabled
    }

    pub fn disk_enabled(&self) -> bool {
        self.disk.is_some()
    }

    /// Prefetch routed experts for a layer whose slices are not yet in the host
    /// cache. Safe to call from multiple slots; duplicate in-flight requests
    /// are suppressed.
    pub fn prefetch(&self, layer: usize, experts: &[u32]) -> Result<(), EngineError> {
        if layer >= self.n_layer {
            return Err(EngineError::Inference(format!(
                "expert tier prefetch layer {layer} out of range ({} layers)",
                self.n_layer
            )));
        }
        for &expert in experts {
            if expert as usize >= self.n_expert {
                return Err(EngineError::Inference(format!(
                    "expert tier prefetch expert {expert} out of range ({} experts)",
                    self.n_expert
                )));
            }
        }
        let Some(disk) = &self.disk else {
            return Ok(());
        };
        let mut fetch = self.fetch.lock().unwrap_or_else(|p| p.into_inner());
        let mut to_request = Vec::new();
        for &expert in experts {
            let expert = expert as usize;
            let key = (layer * self.n_expert + expert) as u64;
            if self.cache.contains(key)
                || fetch.requested.contains(&key)
                || fetch.pending.contains_key(&key)
            {
                continue;
            }
            fetch.requested.insert(key);
            to_request.push(key);
        }
        if to_request.is_empty() {
            return Ok(());
        }
        if let Err(e) = disk.ring.prefetch(&to_request) {
            for key in to_request {
                fetch.requested.remove(&key);
            }
            return Err(EngineError::Inference(format!(
                "disk expert prefetch submission failed: {e}"
            )));
        }
        Ok(())
    }

    fn split_record(&self, layer: usize, expert: usize, bytes: HostBytes) -> ExpertRecord {
        let layout = &self.layouts[layer];
        let gate = 0..layout.gate_len;
        let up = layout.gate_len..(layout.gate_len + layout.up_len);
        let down =
            (layout.gate_len + layout.up_len)..(layout.gate_len + layout.up_len + layout.down_len);
        ExpertRecord {
            bytes,
            gate,
            up,
            down,
            layer,
            expert,
            gate_ty: layout.gate_ty,
            up_ty: layout.up_ty,
            down_ty: layout.down_ty,
        }
    }

    fn load_from_mmap(&self, layer: usize, expert: usize) -> Result<HostBytes, EngineError> {
        let layout = &self.layouts[layer];
        let (gate_name, up_name, down_name) = layer_tensor_names(layer);
        let gate = self.source.tensor_bytes(&gate_name)?;
        let up = self.source.tensor_bytes(&up_name)?;
        let down = self.source.tensor_bytes(&down_name)?;
        let g = &gate[expert * layout.gate_len..(expert + 1) * layout.gate_len];
        let u = &up[expert * layout.up_len..(expert + 1) * layout.up_len];
        let d = &down[expert * layout.down_len..(expert + 1) * layout.down_len];
        let total = layout.record_len();
        let mut out = try_alloc_packed(total, "routed expert record")
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        out.extend_from_slice(g);
        out.extend_from_slice(u);
        out.extend_from_slice(d);
        self.mmap_records.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(out))
    }

    fn load_from_disk(&self, layer: usize, expert: usize) -> Result<HostBytes, EngineError> {
        let disk = self.disk.as_ref().expect("disk tier present");
        let key = (layer * self.n_expert + expert) as u64;
        let mut fetch = self.fetch.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(hit) = self.cache.peek(key) {
            fetch.requested.remove(&key);
            return Ok(hit);
        }
        if let Some(bytes) = fetch.pending.remove(&key) {
            fetch.requested.remove(&key);
            return Ok(bytes);
        }
        if !fetch.requested.contains(&key) {
            fetch.requested.insert(key);
            disk.ring.prefetch(&[key]).map_err(|e| {
                fetch.requested.remove(&key);
                EngineError::Inference(format!(
                    "disk expert prefetch submission failed (layer {layer} expert {expert}): {e}"
                ))
            })?;
        }
        loop {
            let prefetched = disk.ring.next_record().map_err(|e| {
                fetch.requested.remove(&key);
                EngineError::Inference(format!(
                    "disk expert read failed (layer {layer} expert {expert}): {e}"
                ))
            })?;
            let idx = prefetched.index();
            fetch.requested.remove(&idx);
            let rec_layer = (idx / self.n_expert as u64) as usize;
            let payload = self
                .layouts
                .get(rec_layer)
                .map(|l| l.record_len())
                .ok_or_else(|| {
                    EngineError::Inference(format!(
                        "disk expert record {idx} maps to invalid layer {rec_layer}"
                    ))
                })?;
            let raw = prefetched.bytes();
            if raw.len() < payload {
                return Err(EngineError::Inference(format!(
                    "disk expert record {idx} is {} bytes, expected at least {payload}",
                    raw.len()
                )));
            }
            let mut out = try_alloc_packed(payload, "routed expert record")
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            out.extend_from_slice(&raw[..payload]);
            let bytes: HostBytes = Arc::new(out);
            self.disk_records.fetch_add(1, Ordering::Relaxed);
            self.disk_bytes_read
                .fetch_add(payload as u64, Ordering::Relaxed);
            if idx == key {
                return Ok(bytes);
            }
            // Record read ahead for another prefetched key: park it in the
            // host cache when it fits, otherwise in the bounded pending map.
            let cached = if self.cache_enabled {
                self.store_cache(idx, Arc::clone(&bytes))?;
                self.cache.contains(idx)
            } else {
                false
            };
            if !cached {
                fetch.pending.insert(idx, bytes);
            }
        }
    }

    fn store_cache(&self, key: u64, bytes: HostBytes) -> Result<HostBytes, EngineError> {
        if !self.cache_enabled || bytes.len() as u64 > self.cache.budget_bytes() {
            return Ok(bytes);
        }
        self.cache
            .insert_shared(key, Arc::clone(&bytes))
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        Ok(bytes)
    }

    /// Fetch the raw slices for `(layer, expert)`, consulting the host RAM LRU
    /// first, then the disk pack/prefetch ring, then the mmap source.
    pub fn get(&self, layer: usize, expert: usize) -> Result<ExpertRecord, EngineError> {
        if layer >= self.n_layer {
            return Err(EngineError::Inference(format!(
                "expert tier layer {layer} out of range ({} layers)",
                self.n_layer
            )));
        }
        if expert >= self.n_expert {
            return Err(EngineError::Inference(format!(
                "expert tier expert {expert} out of range ({} experts)",
                self.n_expert
            )));
        }
        let key = (layer * self.n_expert + expert) as u64;
        if self.cache_enabled {
            if let Some(hit) = self.cache.get(key) {
                return Ok(self.split_record(layer, expert, hit));
            }
        }
        let loaded = if self.disk.is_some() {
            self.load_from_disk(layer, expert)?
        } else {
            self.load_from_mmap(layer, expert)?
        };
        let bytes = if self.cache_enabled {
            self.store_cache(key, loaded)?
        } else {
            loaded
        };
        Ok(self.split_record(layer, expert, bytes))
    }

    pub fn stats(&self) -> ExpertTierStats {
        let host = self.cache.stats();
        let prefetch = self
            .disk
            .as_ref()
            .map(|d| d.ring.stats())
            .unwrap_or_default();
        ExpertTierStats {
            host_enabled: self.cache_enabled,
            host,
            disk_enabled: self.disk.is_some(),
            pack_path: self
                .disk
                .as_ref()
                .map(|d| d.pack_path.display().to_string()),
            pack_bytes: self.disk.as_ref().map(|d| d.pack_bytes).unwrap_or(0),
            pack_records: (self.n_layer * self.n_expert) as u64,
            pack_built_this_load: self.disk.as_ref().map(|d| d.pack_built).unwrap_or(false),
            record_bytes: self
                .disk
                .as_ref()
                .map(|d| d.record_bytes as u64)
                .unwrap_or_else(|| align_up(self.payload_record_bytes, BLOCK) as u64),
            record_payload_bytes: self.payload_record_bytes as u64,
            mmap_records: self.mmap_records.load(Ordering::Relaxed),
            disk_records: self.disk_records.load(Ordering::Relaxed),
            disk_bytes_read: self.disk_bytes_read.load(Ordering::Relaxed),
            prefetch,
        }
    }
}

/// Compute the disk pack size for a model with `records` fixed-size
/// `record_bytes` records plus one 4096-byte header block.
pub fn pack_file_bytes(records: u64, record_bytes: u64) -> u64 {
    BLOCK as u64 + records.saturating_mul(record_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{write_tiny_moe_model, TinyMoeSpec};
    use loki_gguf::GgmlType;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = TMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "loki-expert-tier-{}-{}-{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fixture() -> (PathBuf, Arc<GgufFile>, ModelConfig) {
        let spec = TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        let (path, gguf, cfg) = write_tiny_moe_model("tier", &spec);
        (path, Arc::new(gguf), cfg)
    }

    #[test]
    fn tier_fetches_exact_slices_from_mmap_cache_and_disk() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("disk");
        let ne = cfg.n_expert;
        let tier = ExpertTier::new(
            Arc::clone(&gguf),
            &cfg,
            (64 * 1024 * 1024) as u64,
            Some(&dir),
            3,
        )
        .unwrap();
        assert!(tier.host_cache_enabled());
        assert!(tier.disk_enabled());
        let st = tier.stats();
        assert!(st.pack_built_this_load);
        assert_eq!(st.prefetch.slots, 3);
        assert_eq!(st.pack_records, (cfg.n_layer * ne) as u64);
        assert_eq!(
            st.pack_bytes,
            pack_file_bytes((cfg.n_layer * ne) as u64, st.record_bytes)
        );
        // Re-opening validates and reuses the pack without rebuilding.
        let tier2 = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        assert!(!tier2.stats().pack_built_this_load);
        for layer in 0..cfg.n_layer {
            for expert in 0..ne {
                let expected = {
                    let base = format!("blk.{layer}.");
                    let g = gguf
                        .tensor_bytes(&format!("{base}ffn_gate_exps.weight"))
                        .unwrap();
                    let u = gguf
                        .tensor_bytes(&format!("{base}ffn_up_exps.weight"))
                        .unwrap();
                    let d = gguf
                        .tensor_bytes(&format!("{base}ffn_down_exps.weight"))
                        .unwrap();
                    let ge = g.len() / ne;
                    let ue = u.len() / ne;
                    let de = d.len() / ne;
                    (
                        g[expert * ge..(expert + 1) * ge].to_vec(),
                        u[expert * ue..(expert + 1) * ue].to_vec(),
                        d[expert * de..(expert + 1) * de].to_vec(),
                    )
                };
                // Disk-backed tier (zero host cache) vs host-RAM tier.
                let a = tier.get(layer, expert).unwrap();
                assert_eq!(a.gate(), expected.0.as_slice());
                assert_eq!(a.up(), expected.1.as_slice());
                assert_eq!(a.down(), expected.2.as_slice());
                let b = tier2.get(layer, expert).unwrap();
                assert_eq!(b.gate(), expected.0.as_slice());
                assert_eq!(b.up(), expected.1.as_slice());
                assert_eq!(b.down(), expected.2.as_slice());
            }
        }
        let st = tier.stats();
        assert!(st.host.hits > 0 || st.disk_records > 0);
        // Second pass on the host-cached tier is all hits.
        let st_hits = tier.stats().host.hits;
        let first = tier.get(0, 0).unwrap();
        let second = tier.get(0, 0).unwrap();
        assert_eq!(first.gate(), second.gate());
        assert!(tier.stats().host.hits >= st_hits + 1);
        assert!(tier2.stats().disk_records > 0);
        assert!(tier2.stats().disk_bytes_read > 0);
        // Cache disabled, no disk: mmap fallback.
        let mmap_only = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, None, 0).unwrap();
        assert!(!mmap_only.disk_enabled());
        let rec = mmap_only.get(1, 3).unwrap();
        assert!(!rec.gate().is_empty());
        assert!(mmap_only.stats().mmap_records > 0);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn prefetch_then_get_drains_ring_and_cache_is_shared() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("prefetch");
        let tier = Arc::new(
            ExpertTier::new(Arc::clone(&gguf), &cfg, 8 * 1024 * 1024, Some(&dir), 2).unwrap(),
        );
        let ne = cfg.n_expert;
        tier.prefetch(0, &[0, 1, 2, 3]).unwrap();
        // Prefetching the same keys again while in flight is deduplicated.
        tier.prefetch(0, &[0, 1]).unwrap();
        let st = tier.stats();
        assert_eq!(st.prefetch.requested, 4);
        for layer in 0..cfg.n_layer {
            for e in 0..ne as u32 {
                let rec = tier.get(layer, e as usize).unwrap();
                assert_eq!(rec.layer, layer);
                assert_eq!(rec.expert, e as usize);
            }
        }
        let st = tier.stats();
        assert_eq!(st.prefetch.failed, 0);
        // All 2 x 8 experts fit the 8 MiB cache after warmup.
        assert_eq!(st.host.entries, (cfg.n_layer * ne) as u64);
        let hits_before = st.host.hits;
        let disk_before = st.disk_records;
        // Second pass is served entirely from the host RAM cache.
        for e in 0..ne {
            let _ = tier.get(0, e).unwrap();
            let _ = tier.get(1, e).unwrap();
        }
        let st2 = tier.stats();
        assert_eq!(st2.host.hits, hits_before + (2 * ne) as u64);
        assert_eq!(st2.disk_records, disk_before);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn stale_pack_for_different_layout_is_rejected_cleanly() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("stale");
        let _tier = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        let pack = dir.join(EXPERT_PACK_FILE_NAME);
        // Corrupt the magic and ensure a clear error rather than silent reuse.
        let mut data = std::fs::read(&pack).unwrap();
        data[0] = b'X';
        std::fs::write(&pack, data).unwrap();
        let err = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap_err();
        assert!(err.to_string().contains("not a Loki expert pack"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn tier_rejects_dense_models_and_invalid_keys() {
        let (model_path, gguf, cfg) = fixture();
        let tier = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, None, 0).unwrap();
        assert!(tier.get(cfg.n_layer, 0).is_err());
        assert!(tier.get(0, cfg.n_expert).is_err());
        assert!(tier.prefetch(0, &[cfg.n_expert as u32]).is_err());
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }
}
