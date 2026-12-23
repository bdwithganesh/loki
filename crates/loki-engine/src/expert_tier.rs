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
//! Pack format (little-endian, version 2):
//! * block 0 (4096 bytes): magic `LOKIEXP1`, version `u32` (2), `n_layer`
//!   `u32`, `n_expert` `u32`, reserved `u32`, `record_bytes` `u64`,
//!   `source_identity [u8; 32]` (content hash of model metadata, tensor
//!   layout/quant types and routed-expert bytes), `payload_checksum [u8; 32]`
//!   (content hash of all record payload bytes), 32 reserved bytes, then per
//!   layer `gate_len`/`up_len`/`down_len` as `u32` triples and `gate_ty`/
//!   `up_ty`/`down_ty` as `u8` GGML type ids (16 bytes per layer; at most
//!   [`MAX_PACK_LAYERS`] layers);
//! * blocks `1..`: one fixed `record_bytes` record per `(layer, expert)` in
//!   layer-major order; each record is `gate | up | down` followed by zero
//!   padding to `record_bytes` (a multiple of 4096).
//!
//! The pack is validated on every reuse for model/quant identity, per-layer
//! types/lengths and the payload checksum; a foreign/stale/corrupted pack is
//! rejected with a clear error instead of being silently misinterpreted.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_gguf::{GgmlType, GgufFile};
use serde::{Deserialize, Serialize};

use crate::config::ModelConfig;
use crate::disk_stream::{DiskStreamError, PrefetchRing, PrefetchStats, RecordStore};
use crate::host_cache::{try_alloc_packed, HostBytes, HostCache, HostCacheStats};
use crate::EngineError;

pub const EXPERT_PACK_MAGIC: &[u8; 8] = b"LOKIEXP1";
pub const EXPERT_PACK_VERSION: u32 = 2;
pub const EXPERT_PACK_HEADER_BYTES: usize = 4096;
pub const EXPERT_PACK_HEADER_PREFIX_BYTES: usize = 128;
pub const EXPERT_PACK_LAYER_ENTRY_BYTES: usize = 16;
/// Maximum transformer layers representable in the fixed 4096-byte header.
pub const MAX_PACK_LAYERS: usize =
    (EXPERT_PACK_HEADER_BYTES - EXPERT_PACK_HEADER_PREFIX_BYTES) / EXPERT_PACK_LAYER_ENTRY_BYTES;
pub const EXPERT_PACK_FILE_NAME: &str = "loki-experts.lokipack";
const BLOCK: usize = 4096;
static PACK_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Deterministic 256-bit content hash (four independent 64-bit FNV-1a lanes
/// with distinct offset bases, folding 8-byte chunks plus the tail). Used for
/// pack source identity and payload corruption detection; it is an integrity
/// hash, not a cryptographic signature.
#[derive(Clone)]
struct Hasher256 {
    lanes: [u64; 4],
}

impl Hasher256 {
    fn new() -> Self {
        Self {
            lanes: [
                0xcbf2_9ce4_8422_2325,
                0x9e37_79b9_7f4a_7c15,
                0x8422_2325_cbf2_9ce4,
                0xd1b5_4a32_d192_ed03,
            ],
        }
    }

    fn update(&mut self, data: &[u8]) {
        const PRIMES: [u64; 4] = [
            0x0000_0100_0000_01b3,
            0x0000_0100_0000_01b5,
            0x0000_0100_0000_01b9,
            0x0000_0100_0000_01bb,
        ];
        let mut chunks = data.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            for (lane, prime) in self.lanes.iter_mut().zip(PRIMES.iter()) {
                *lane ^= word;
                *lane = lane.wrapping_mul(*prime);
                *lane ^= *lane >> 29;
            }
        }
        for &byte in chunks.remainder() {
            for (lane, prime) in self.lanes.iter_mut().zip(PRIMES.iter()) {
                *lane ^= byte as u64;
                *lane = lane.wrapping_mul(*prime);
            }
        }
    }

    fn update_u64(&mut self, value: u64) {
        self.update(&value.to_le_bytes());
    }

    fn update_str(&mut self, value: &str) {
        self.update_u64(value.len() as u64);
        self.update(value.as_bytes());
    }

    fn finish(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, lane) in self.lanes.iter().enumerate() {
            // Final avalanche so the four lanes are well separated.
            let mut x = *lane;
            x ^= x >> 30;
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            out[i * 8..(i + 1) * 8].copy_from_slice(&x.to_le_bytes());
        }
        out
    }
}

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

struct DeferredDisk {
    dir: PathBuf,
    slots: usize,
    config: ModelConfig,
}

/// Disk-tier construction state. Eager construction populates `Ready`
/// immediately (CPU paths preserve the historical "pack built on this load"
/// stats); the GPU offload paths use `Deferred` so the first-use pack
/// build/validation happens only when a disk fetch/prefetch actually occurs.
enum DiskSlot {
    Disabled,
    Deferred(Box<DeferredDisk>),
    Ready(Arc<DiskTier>),
    Failed(String),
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
    disk: Mutex<DiskSlot>,
    source: Arc<GgufFile>,
    fetch: Mutex<FetchState>,
    mmap_records: AtomicU64,
    disk_records: AtomicU64,
    disk_bytes_read: AtomicU64,
    #[cfg(test)]
    test_fail_next_record: AtomicU64,
}

impl std::fmt::Debug for ExpertTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("ExpertTier")
            .field("n_layer", &self.n_layer)
            .field("n_expert", &self.n_expert)
            .field("host_enabled", &self.cache_enabled)
            .field("disk_enabled", &self.disk_enabled())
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
    if cfg.n_layer > MAX_PACK_LAYERS {
        return Err(EngineError::Inference(format!(
            "expert pack header supports at most {MAX_PACK_LAYERS} layers ({} bytes per layer entry in a {EXPERT_PACK_HEADER_BYTES}-byte header), but the model has {} layers",
            EXPERT_PACK_LAYER_ENTRY_BYTES, cfg.n_layer
        )));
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
            if per > u32::MAX as usize {
                return Err(EngineError::Inference(format!(
                    "expert tensor '{name}' expert slice size {per} exceeds the 32-bit pack header limit"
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
    source_identity: &[u8; 32],
    payload_checksum: &[u8; 32],
) -> Result<Vec<u8>, EngineError> {
    if layouts.len() > MAX_PACK_LAYERS {
        return Err(EngineError::Inference(format!(
            "expert pack header supports at most {MAX_PACK_LAYERS} layers, got {}",
            layouts.len()
        )));
    }
    if n_expert > u32::MAX as usize {
        return Err(EngineError::Inference(format!(
            "expert count {n_expert} exceeds the 32-bit pack header limit"
        )));
    }
    let mut h = vec![0u8; EXPERT_PACK_HEADER_BYTES];
    h[0..8].copy_from_slice(EXPERT_PACK_MAGIC);
    h[8..12].copy_from_slice(&EXPERT_PACK_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(layouts.len() as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(n_expert as u32).to_le_bytes());
    h[20..24].copy_from_slice(&0u32.to_le_bytes());
    h[24..32].copy_from_slice(&(record_bytes as u64).to_le_bytes());
    h[32..64].copy_from_slice(source_identity);
    h[64..96].copy_from_slice(payload_checksum);
    let mut off = EXPERT_PACK_HEADER_PREFIX_BYTES;
    for l in layouts {
        let gl = u32::try_from(l.gate_len).map_err(|_| {
            EngineError::Inference(format!("gate slice length {} exceeds u32", l.gate_len))
        })?;
        let ul = u32::try_from(l.up_len).map_err(|_| {
            EngineError::Inference(format!("up slice length {} exceeds u32", l.up_len))
        })?;
        let dl = u32::try_from(l.down_len).map_err(|_| {
            EngineError::Inference(format!("down slice length {} exceeds u32", l.down_len))
        })?;
        h[off..off + 4].copy_from_slice(&gl.to_le_bytes());
        h[off + 4..off + 8].copy_from_slice(&ul.to_le_bytes());
        h[off + 8..off + 12].copy_from_slice(&dl.to_le_bytes());
        h[off + 12] = l.gate_ty as u8;
        h[off + 13] = l.up_ty as u8;
        h[off + 14] = l.down_ty as u8;
        h[off + 15] = 0;
        off += EXPERT_PACK_LAYER_ENTRY_BYTES;
    }
    Ok(h)
}

type PayloadChecksum = [u8; 32];

fn validate_header(
    header: &[u8],
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
    source_identity: &[u8; 32],
    path: &Path,
) -> Result<PayloadChecksum, EngineError> {
    if header.len() != EXPERT_PACK_HEADER_BYTES || &header[0..8] != EXPERT_PACK_MAGIC {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' is not a Loki expert pack (bad magic/size); remove it or choose another --moe-expert-dir",
            path.display()
        )));
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if version != EXPERT_PACK_VERSION {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' has unsupported version {version} (expected {EXPERT_PACK_VERSION}); remove it or choose another --moe-expert-dir",
            path.display()
        )));
    }
    let h_layers = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let h_experts = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    let h_record = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
    if h_layers > MAX_PACK_LAYERS || layouts.len() > MAX_PACK_LAYERS {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' has invalid layer count {h_layers} (max {MAX_PACK_LAYERS})",
            path.display()
        )));
    }
    if h_layers != layouts.len() || h_experts != n_expert || h_record != record_bytes {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' layout mismatch: pack has {h_layers} layers x {h_experts} experts, {h_record}-byte records; model needs {} layers x {n_expert} experts, {record_bytes}-byte records. Use a different --moe-expert-dir or remove the stale pack",
            path.display(),
            layouts.len()
        )));
    }
    if &header[32..64] != source_identity {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' belongs to a different model or quantization (source identity mismatch); use a different --moe-expert-dir or remove the stale pack",
            path.display()
        )));
    }
    let payload_checksum: PayloadChecksum = header[64..96].try_into().unwrap();
    let mut off = EXPERT_PACK_HEADER_PREFIX_BYTES;
    for (layer, layout) in layouts.iter().enumerate() {
        if off + EXPERT_PACK_LAYER_ENTRY_BYTES > header.len() {
            return Err(EngineError::Inference(format!(
                "disk expert pack '{}' header is truncated for layer {layer}",
                path.display()
            )));
        }
        let gl = u32::from_le_bytes(header[off..off + 4].try_into().unwrap()) as usize;
        let ul = u32::from_le_bytes(header[off + 4..off + 8].try_into().unwrap()) as usize;
        let dl = u32::from_le_bytes(header[off + 8..off + 12].try_into().unwrap()) as usize;
        let gate_ty = GgmlType::from_u32(header[off + 12] as u32).map_err(|_| {
            EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} has invalid gate type id {}",
                path.display(),
                header[off + 12]
            ))
        })?;
        let up_ty = GgmlType::from_u32(header[off + 13] as u32).map_err(|_| {
            EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} has invalid up type id {}",
                path.display(),
                header[off + 13]
            ))
        })?;
        let down_ty = GgmlType::from_u32(header[off + 14] as u32).map_err(|_| {
            EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} has invalid down type id {}",
                path.display(),
                header[off + 14]
            ))
        })?;
        off += EXPERT_PACK_LAYER_ENTRY_BYTES;
        if gl != layout.gate_len || ul != layout.up_len || dl != layout.down_len {
            return Err(EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} slice sizes mismatch: pack [{gl},{ul},{dl}], model [{},{},{}]. Use a different --moe-expert-dir or remove the stale pack",
                path.display(),
                layout.gate_len,
                layout.up_len,
                layout.down_len
            )));
        }
        if gate_ty != layout.gate_ty || up_ty != layout.up_ty || down_ty != layout.down_ty {
            return Err(EngineError::Inference(format!(
                "disk expert pack '{}' layer {layer} quant types mismatch: pack [{:?},{:?},{:?}], model [{:?},{:?},{:?}]. Use a different --moe-expert-dir or remove the stale pack",
                path.display(),
                gate_ty,
                up_ty,
                down_ty,
                layout.gate_ty,
                layout.up_ty,
                layout.down_ty
            )));
        }
    }
    Ok(payload_checksum)
}

fn layer_tensor_names(layer: usize) -> (String, String, String) {
    (
        format!("blk.{layer}.ffn_gate_exps.weight"),
        format!("blk.{layer}.ffn_up_exps.weight"),
        format!("blk.{layer}.ffn_down_exps.weight"),
    )
}

/// Path-independent source identity: model metadata/config, every tensor's
/// name/type/dims/byte length (so quant-type changes are detected even when
/// slice lengths coincide), and a content hash of all routed-expert slices.
fn compute_source_identity(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    layouts: &[LayerLayout],
) -> Result<[u8; 32], EngineError> {
    let mut h = Hasher256::new();
    h.update_str("loki-expert-source-v2");
    h.update_str(&cfg.arch);
    h.update_str(&cfg.name);
    for value in [
        cfg.n_vocab as u64,
        cfg.n_embd as u64,
        cfg.n_layer as u64,
        cfg.n_ff as u64,
        cfg.n_head as u64,
        cfg.n_head_kv as u64,
        cfg.key_len as u64,
        cfg.value_len as u64,
        cfg.n_expert as u64,
        cfg.n_expert_used as u64,
        cfg.n_ff_expert as u64,
    ] {
        h.update_u64(value);
    }
    for key in [
        "general.name",
        "general.architecture",
        "general.file_type",
        "general.quantization_version",
    ] {
        if let Some(value) = gguf.get(key) {
            h.update_str(key);
            h.update_str(&format!("{value:?}"));
        }
    }
    if let Some(meta) = gguf.metadata().get("tokenizer.ggml.tokens") {
        h.update_str("tokenizer.ggml.tokens");
        h.update_str(&format!("{meta:?}"));
    }
    for info in gguf.tensors() {
        h.update_str(&info.name);
        h.update_u64(info.ty as u64);
        h.update_u64(info.byte_len);
        h.update_u64(info.dims.len() as u64);
        for &dim in &info.dims {
            h.update_u64(dim);
        }
    }
    for layer in 0..layouts.len() {
        let (gate_name, up_name, down_name) = layer_tensor_names(layer);
        h.update(&gguf.tensor_bytes(&gate_name)?);
        h.update(&gguf.tensor_bytes(&up_name)?);
        h.update(&gguf.tensor_bytes(&down_name)?);
    }
    Ok(h.finish())
}

struct TempPackGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for TempPackGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn reject_symlink(path: &Path, what: &str) -> Result<(), EngineError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(EngineError::Inference(format!(
            "refusing to use {what} '{}': symlinks are not allowed in the expert pack directory",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(EngineError::Inference(format!(
            "failed to inspect {what} '{}': {e}",
            path.display()
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_pack_file(
    gguf: &GgufFile,
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
    source_identity: &[u8; 32],
    dir: &Path,
    path: &Path,
) -> Result<(), EngineError> {
    std::fs::create_dir_all(dir).map_err(|e| {
        EngineError::Inference(format!(
            "failed to create --moe-expert-dir '{}': {e}",
            dir.display()
        ))
    })?;
    reject_symlink(path, "expert pack")?;
    let n = PACK_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        "{EXPERT_PACK_FILE_NAME}.tmp.{}.{}",
        std::process::id(),
        n
    ));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| {
            EngineError::Inference(format!(
                "failed to create unique expert pack temp file '{}': {e}",
                tmp.display()
            ))
        })?;
    let mut guard = TempPackGuard {
        path: tmp.clone(),
        armed: true,
    };
    let io_err = |what: &str, e: std::io::Error| {
        EngineError::Inference(format!(
            "failed to write expert pack '{}' ({what}): {e}",
            tmp.display()
        ))
    };
    let payload_checksum = {
        let mut w = BufWriter::new(file);
        w.write_all(&vec![0u8; EXPERT_PACK_HEADER_BYTES])
            .map_err(|e| io_err("header placeholder", e))?;
        let mut payload_hasher = Hasher256::new();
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
                payload_hasher.update(g);
                payload_hasher.update(u);
                payload_hasher.update(d);
                w.write_all(g).map_err(|e| io_err("gate slice", e))?;
                w.write_all(u).map_err(|e| io_err("up slice", e))?;
                w.write_all(d).map_err(|e| io_err("down slice", e))?;
                let used = layout.record_len();
                let mut remaining = record_bytes.saturating_sub(used);
                while remaining > 0 {
                    let count = remaining.min(pad.len());
                    w.write_all(&pad[..count])
                        .map_err(|e| io_err("record padding", e))?;
                    remaining -= count;
                }
            }
        }
        let checksum = payload_hasher.finish();
        w.flush().map_err(|e| io_err("flush", e))?;
        let mut file = w
            .into_inner()
            .map_err(|e| io_err("flush buffer", e.into_error()))?;
        let header = header_bytes(layouts, n_expert, record_bytes, source_identity, &checksum)?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| io_err("seek header", e))?;
        file.write_all(&header).map_err(|e| io_err("header", e))?;
        file.flush().map_err(|e| io_err("flush header", e))?;
        file.sync_all().map_err(|e| io_err("sync", e))?;
        checksum
    };
    let _ = payload_checksum;
    reject_symlink(path, "expert pack")?;
    std::fs::rename(&tmp, path).map_err(|e| {
        EngineError::Inference(format!(
            "failed to atomically publish expert pack '{}' from '{}': {e}",
            path.display(),
            tmp.display()
        ))
    })?;
    guard.armed = false;
    if let Ok(dir_handle) = File::open(dir) {
        // Best-effort directory metadata sync after rename (ignored on
        // platforms where directories cannot be synced).
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn verify_payload_checksum(
    ring: &PrefetchRing,
    layouts: &[LayerLayout],
    n_expert: usize,
    expected: &[u8; 32],
    path: &Path,
) -> Result<(), EngineError> {
    let records = (layouts.len() * n_expert) as u64;
    let indices: Vec<u64> = (0..records).collect();
    ring.prefetch(&indices).map_err(|e| {
        EngineError::Inference(format!(
            "failed to start payload verification for expert pack '{}': {e}",
            path.display()
        ))
    })?;
    let mut hasher = Hasher256::new();
    for _ in 0..records {
        let record = ring.next_record().map_err(|e| {
            EngineError::Inference(format!(
                "failed to verify expert pack '{}': {e}",
                path.display()
            ))
        })?;
        let layer = (record.index() as usize) / n_expert;
        let payload = layouts.get(layer).map(|l| l.record_len()).ok_or_else(|| {
            EngineError::Inference(format!(
                "expert pack '{}' record {} maps to invalid layer {layer}",
                path.display(),
                record.index()
            ))
        })?;
        let raw = record.bytes();
        if raw.len() < payload {
            return Err(EngineError::Inference(format!(
                "expert pack '{}' record {} is {} bytes, expected at least {payload}",
                path.display(),
                record.index(),
                raw.len()
            )));
        }
        hasher.update(&raw[..payload]);
    }
    if &hasher.finish() != expected {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' payload checksum mismatch (corrupted or modified); remove it or choose another --moe-expert-dir",
            path.display()
        )));
    }
    Ok(())
}

fn open_disk_tier(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    layouts: &[LayerLayout],
    n_expert: usize,
    record_bytes: usize,
    slots: usize,
    dir: &Path,
) -> Result<DiskTier, EngineError> {
    std::fs::create_dir_all(dir).map_err(|e| {
        EngineError::Inference(format!(
            "failed to create --moe-expert-dir '{}': {e}",
            dir.display()
        ))
    })?;
    let pack_path = dir.join(EXPERT_PACK_FILE_NAME);
    reject_symlink(&pack_path, "expert pack")?;
    let source_identity = compute_source_identity(gguf, cfg, layouts)?;
    let mut pack_built = false;
    if !pack_path.exists() {
        build_pack_file(
            gguf,
            layouts,
            n_expert,
            record_bytes,
            &source_identity,
            dir,
            &pack_path,
        )?;
        pack_built = true;
    }
    let store = Arc::new(RecordStore::open(&pack_path, 1, record_bytes).map_err(|e| {
        EngineError::Inference(format!(
            "failed to open disk expert pack '{}': {e}",
            pack_path.display()
        ))
    })?);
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
    let payload_checksum = validate_header(
        &header,
        layouts,
        n_expert,
        record_bytes,
        &source_identity,
        &pack_path,
    )?;
    let records = (layouts.len() * n_expert) as u64;
    if store.record_count() != records {
        return Err(EngineError::Inference(format!(
            "disk expert pack '{}' holds {} records, expected {records}",
            pack_path.display(),
            store.record_count()
        )));
    }
    let pack_bytes = store.info().total_blocks * BLOCK as u64;
    let ring = PrefetchRing::new(Arc::clone(&store), slots).map_err(|e| {
        EngineError::Inference(format!(
            "failed to start prefetch ring for '{}': {e}",
            pack_path.display()
        ))
    })?;
    if !pack_built {
        verify_payload_checksum(&ring, layouts, n_expert, &payload_checksum, &pack_path)?;
    }
    Ok(DiskTier {
        pack_path,
        pack_bytes,
        pack_built,
        record_bytes,
        ring,
    })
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
    ///
    /// This eager constructor builds/validates the disk pack immediately (CPU
    /// paths). Use [`ExpertTier::new_deferred_disk`] to defer the pack
    /// build/validation until the first disk fetch/prefetch (GPU tiers).
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: &ModelConfig,
        host_cache_bytes: u64,
        disk_dir: Option<&Path>,
        prefetch_slots: u32,
    ) -> Result<Self, EngineError> {
        Self::new_impl(gguf, cfg, host_cache_bytes, disk_dir, prefetch_slots, false)
    }

    /// Like [`ExpertTier::new`], but a configured disk pack is opened/built
    /// lazily on the first disk prefetch/fetch. Until then
    /// `pack_built_this_load` is false and the directory is untouched, so a
    /// full-GPU run whose cache never misses never builds a pack.
    pub fn new_deferred_disk(
        gguf: Arc<GgufFile>,
        cfg: &ModelConfig,
        host_cache_bytes: u64,
        disk_dir: Option<&Path>,
        prefetch_slots: u32,
    ) -> Result<Self, EngineError> {
        Self::new_impl(gguf, cfg, host_cache_bytes, disk_dir, prefetch_slots, true)
    }

    fn new_impl(
        gguf: Arc<GgufFile>,
        cfg: &ModelConfig,
        host_cache_bytes: u64,
        disk_dir: Option<&Path>,
        prefetch_slots: u32,
        defer_disk: bool,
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
        let disk = if let Some(dir) = disk_dir {
            let slots = if prefetch_slots == 0 {
                crate::offload::DEFAULT_PREFETCH_SLOTS
            } else {
                prefetch_slots
            } as usize;
            if !(crate::disk_stream::MIN_PREFETCH_SLOTS..=crate::disk_stream::MAX_PREFETCH_SLOTS)
                .contains(&slots)
            {
                return Err(EngineError::Inference(format!(
                    "disk expert prefetch slots must be in {}..={} (got {slots})",
                    crate::disk_stream::MIN_PREFETCH_SLOTS,
                    crate::disk_stream::MAX_PREFETCH_SLOTS
                )));
            }
            if defer_disk {
                DiskSlot::Deferred(Box::new(DeferredDisk {
                    dir: dir.to_path_buf(),
                    slots,
                    config: cfg.clone(),
                }))
            } else {
                let tier = open_disk_tier(
                    gguf.as_ref(),
                    cfg,
                    &layouts,
                    n_expert,
                    record_bytes,
                    slots,
                    dir,
                )?;
                DiskSlot::Ready(Arc::new(tier))
            }
        } else {
            DiskSlot::Disabled
        };
        Ok(Self {
            n_layer: layouts.len(),
            n_expert,
            layouts,
            payload_record_bytes: max_record,
            cache,
            cache_enabled,
            disk: Mutex::new(disk),
            source: gguf,
            fetch: Mutex::new(FetchState {
                requested: std::collections::HashSet::new(),
                pending: std::collections::HashMap::new(),
            }),
            mmap_records: AtomicU64::new(0),
            disk_records: AtomicU64::new(0),
            disk_bytes_read: AtomicU64::new(0),
            #[cfg(test)]
            test_fail_next_record: AtomicU64::new(u64::MAX),
        })
    }

    /// Ensure a deferred disk tier is open/built, returning it (or `None` when
    /// no disk tier is configured). Failed initialization is cached and
    /// reported on every subsequent call.
    fn ensure_disk(&self) -> Result<Option<Arc<DiskTier>>, EngineError> {
        let mut slot = self.disk.lock().unwrap_or_else(|p| p.into_inner());
        match &*slot {
            DiskSlot::Disabled => Ok(None),
            DiskSlot::Ready(tier) => Ok(Some(Arc::clone(tier))),
            DiskSlot::Failed(message) => Err(EngineError::Inference(message.clone())),
            DiskSlot::Deferred(spec) => {
                let record_bytes = align_up(self.payload_record_bytes, BLOCK);
                let result = open_disk_tier(
                    self.source.as_ref(),
                    &spec.config,
                    &self.layouts,
                    self.n_expert,
                    record_bytes,
                    spec.slots,
                    &spec.dir,
                );
                match result {
                    Ok(tier) => {
                        let tier = Arc::new(tier);
                        *slot = DiskSlot::Ready(Arc::clone(&tier));
                        Ok(Some(tier))
                    }
                    Err(err) => {
                        let message = err.to_string();
                        *slot = DiskSlot::Failed(message);
                        Err(err)
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn fail_next_record(&self, index: u64) {
        self.test_fail_next_record.store(index, Ordering::Relaxed);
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
        let slot = self.disk.lock().unwrap_or_else(|p| p.into_inner());
        matches!(&*slot, DiskSlot::Deferred(_) | DiskSlot::Ready(_))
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
        if experts.is_empty() {
            return Ok(());
        }
        let Some(disk) = self.ensure_disk()? else {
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
        let disk = self.ensure_disk()?.ok_or_else(|| {
            EngineError::Inference("disk expert tier is not configured".to_string())
        })?;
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
            let prefetched = match disk.ring.next_record() {
                Ok(record) => record,
                Err(DiskStreamError::ReadFailed { index, message }) => {
                    // The failed record may have been prefetched ahead of the
                    // requested key. Drop its requested marker so a later get
                    // for it re-enqueues instead of waiting forever on an
                    // empty ring.
                    fetch.requested.remove(&index);
                    if index == key {
                        return Err(EngineError::Inference(format!(
                            "disk expert read failed (layer {layer} expert {expert}): record {index}: {message}"
                        )));
                    }
                    continue;
                }
                Err(e) => {
                    // Ring canceled/stopped: no queued record can complete;
                    // clear all markers so callers can retry/report clearly.
                    fetch.requested.clear();
                    return Err(EngineError::Inference(format!(
                        "disk expert read failed (layer {layer} expert {expert}): {e}"
                    )));
                }
            };
            let idx = prefetched.index();
            fetch.requested.remove(&idx);
            #[cfg(test)]
            if self.test_fail_next_record.load(Ordering::Relaxed) == idx {
                self.test_fail_next_record
                    .store(u64::MAX, Ordering::Relaxed);
                if idx == key {
                    return Err(EngineError::Inference(format!(
                        "disk expert read failed (layer {layer} expert {expert}): injected failure for record {idx}"
                    )));
                }
                continue;
            }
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
        let loaded = if self.disk_configured() {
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

    fn disk_configured(&self) -> bool {
        let slot = self.disk.lock().unwrap_or_else(|p| p.into_inner());
        !matches!(&*slot, DiskSlot::Disabled)
    }

    pub fn stats(&self) -> ExpertTierStats {
        let host = self.cache.stats();
        let payload_record = align_up(self.payload_record_bytes, BLOCK) as u64;
        let slot = self.disk.lock().unwrap_or_else(|p| p.into_inner());
        let (disk_enabled, pack_path, pack_bytes, pack_built, record_bytes, prefetch) = match &*slot
        {
            DiskSlot::Disabled => (
                false,
                None,
                0,
                false,
                payload_record,
                PrefetchStats::default(),
            ),
            DiskSlot::Deferred(spec) => {
                let prefetch = PrefetchStats {
                    slots: spec.slots as u64,
                    record_bytes: payload_record,
                    staging_bound_bytes: payload_record.saturating_mul(spec.slots as u64),
                    ..PrefetchStats::default()
                };
                (
                    true,
                    Some(spec.dir.join(EXPERT_PACK_FILE_NAME).display().to_string()),
                    0,
                    false,
                    payload_record,
                    prefetch,
                )
            }
            DiskSlot::Ready(tier) => (
                true,
                Some(tier.pack_path.display().to_string()),
                tier.pack_bytes,
                tier.pack_built,
                tier.record_bytes as u64,
                tier.ring.stats(),
            ),
            DiskSlot::Failed(_) => (
                false,
                None,
                0,
                false,
                payload_record,
                PrefetchStats::default(),
            ),
        };
        drop(slot);
        ExpertTierStats {
            host_enabled: self.cache_enabled,
            host,
            disk_enabled,
            pack_path,
            pack_bytes,
            pack_records: (self.n_layer * self.n_expert) as u64,
            pack_built_this_load: pack_built,
            record_bytes,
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

    #[test]
    fn rejects_pack_from_different_model_or_quant_or_corrupted_payload() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("foreign");
        let _tier = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        let pack = dir.join(EXPERT_PACK_FILE_NAME);

        // Same geometry/quant, different weights (different model seed):
        // must reject by source identity instead of reusing the pack.
        let mut spec2 = crate::test_support::TinyMoeSpec::small("qwen3moe", GgmlType::F32);
        spec2.seed ^= 0x55aa;
        let (model2, gguf2, cfg2) = write_tiny_moe_model("tier-foreign", &spec2);
        let gguf2 = Arc::new(gguf2);
        let err = ExpertTier::new(Arc::clone(&gguf2), &cfg2, 0, Some(&dir), 2).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("different model or quantization"),
            "expected source identity mismatch, got: {msg}"
        );

        // Quant-type change in the header (same lengths): must reject.
        let mut data = std::fs::read(&pack).unwrap();
        let type_off = EXPERT_PACK_HEADER_PREFIX_BYTES + 12; // layer 0 gate_ty
        data[type_off] = GgmlType::F16 as u8;
        std::fs::write(&pack, &data).unwrap();
        let err = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("quant types mismatch"),
            "expected quant-type mismatch, got: {msg}"
        );

        // Restore valid header byte, then corrupt one payload byte: the
        // stored payload checksum must reject it on reuse.
        data[type_off] = GgmlType::F32 as u8;
        data[EXPERT_PACK_HEADER_BYTES + 17] ^= 0xA5;
        std::fs::write(&pack, &data).unwrap();
        let err = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("payload checksum mismatch"),
            "expected payload checksum mismatch, got: {msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
        let _ = std::fs::remove_dir_all(model2.parent().unwrap());
    }

    #[test]
    fn concurrent_first_use_pack_build_publishes_valid_pack_and_cleans_temps() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("concurrent");
        let mut handles = Vec::new();
        for _ in 0..2 {
            let gguf = Arc::clone(&gguf);
            let cfg = cfg.clone();
            let dir = dir.clone();
            handles.push(std::thread::spawn(move || {
                ExpertTier::new(gguf, &cfg, 0, Some(&dir), 2).map(|t| t.stats())
            }));
        }
        for handle in handles {
            let stats = handle.join().unwrap().expect("concurrent tier build");
            assert!(stats.disk_enabled);
            assert!(stats.prefetch.slots == 2);
        }
        let entries: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert!(
            entries.iter().all(|n| !n.contains(".tmp.")),
            "temp pack files leaked: {entries:?}"
        );
        assert!(entries.iter().any(|n| n == EXPERT_PACK_FILE_NAME));
        // A fresh open reuses and validates the published pack.
        let tier = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        assert!(!tier.stats().pack_built_this_load);
        let rec = tier.get(0, 0).unwrap();
        assert!(!rec.gate().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn deferred_disk_tier_builds_pack_only_on_first_disk_use() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("deferred");
        let tier =
            ExpertTier::new_deferred_disk(Arc::clone(&gguf), &cfg, 1024 * 1024, Some(&dir), 3)
                .unwrap();
        assert!(tier.disk_enabled());
        let st = tier.stats();
        assert!(!st.pack_built_this_load);
        assert_eq!(st.pack_bytes, 0);
        assert_eq!(st.prefetch.slots, 3);
        assert!(
            !dir.join(EXPERT_PACK_FILE_NAME).exists(),
            "deferred tier must not build the pack at load"
        );
        // First fetch initializes the pack (built now) and returns exact data.
        let rec = tier.get(1, 2).unwrap();
        assert!(!rec.gate().is_empty());
        let st = tier.stats();
        assert!(st.pack_built_this_load);
        assert!(st.pack_bytes > 0);
        assert!(dir.join(EXPERT_PACK_FILE_NAME).exists());
        // A second deferred tier validates/reuses the pack on first use only.
        let tier2 =
            ExpertTier::new_deferred_disk(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        assert!(!tier2.stats().pack_built_this_load);
        let rec2 = tier2.get(0, 0).unwrap();
        assert_eq!(rec2.layer, 0);
        let st2 = tier2.stats();
        assert!(!st2.pack_built_this_load);
        assert!(st2.disk_records > 0);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn deferred_disk_init_failure_is_clear_and_sticky() {
        let (model_path, gguf, cfg) = fixture();
        let root = temp_dir("deferred-fail");
        let bad_dir = root.join("not-a-directory");
        std::fs::write(&bad_dir, b"file").unwrap();
        let tier =
            ExpertTier::new_deferred_disk(Arc::clone(&gguf), &cfg, 0, Some(&bad_dir), 2).unwrap();
        for _ in 0..2 {
            let err = tier.get(0, 0).unwrap_err().to_string();
            assert!(err.contains("--moe-expert-dir"), "{err}");
            assert!(err.contains("failed to create"), "{err}");
        }
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn failed_ahead_record_is_dropped_from_requested_state_and_does_not_hang() {
        let (model_path, gguf, cfg) = fixture();
        let dir = temp_dir("fail-ahead");
        let tier = ExpertTier::new(Arc::clone(&gguf), &cfg, 0, Some(&dir), 2).unwrap();
        // Records are layer-major: key 0 = (layer 0, expert 0), key 1 = (0,1).
        tier.fail_next_record(0);
        tier.prefetch(0, &[0, 1]).unwrap();
        // get(1) drains ahead-record 0 first; the injected failure must not
        // leave key 0 marked requested, and get(1) must still succeed.
        let rec1 = tier.get(0, 1).unwrap();
        assert_eq!(rec1.expert, 1);
        // A later get(0) must re-enqueue instead of blocking on stale state.
        let rec0 = tier.get(0, 0).unwrap();
        assert_eq!(rec0.layer, 0);
        assert_eq!(rec0.expert, 0);
        assert!(!rec0.gate().is_empty());
        let st = tier.stats();
        assert_eq!(st.prefetch.failed, 0, "ring itself did not fail");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_path.parent().unwrap());
    }

    #[test]
    fn header_layer_capacity_and_crafted_headers_are_checked_without_panics() {
        let dummy = [0u8; 32];
        let layout = LayerLayout {
            gate_ty: GgmlType::F32,
            up_ty: GgmlType::F32,
            down_ty: GgmlType::F32,
            gate_len: 16,
            up_len: 16,
            down_len: 16,
        };
        assert_eq!(MAX_PACK_LAYERS, 248);
        let too_many = vec![layout.clone(); MAX_PACK_LAYERS + 1];
        let err = header_bytes(&too_many, 1, 4096, &dummy, &dummy).unwrap_err();
        assert!(err.to_string().contains("at most 248"), "{err}");

        let mut header = vec![0u8; EXPERT_PACK_HEADER_BYTES];
        header[0..8].copy_from_slice(EXPERT_PACK_MAGIC);
        header[8..12].copy_from_slice(&EXPERT_PACK_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&(MAX_PACK_LAYERS as u32).to_le_bytes());
        header[16..20].copy_from_slice(&1u32.to_le_bytes());
        header[24..32].copy_from_slice(&4096u64.to_le_bytes());
        // h_layers=248 with an empty model layout: clean layout error, no OOB panic.
        let err = validate_header(&header, &[], 1, 4096, &dummy, Path::new("crafted.lokipack"))
            .unwrap_err();
        assert!(err.to_string().contains("layout mismatch"), "{err}");

        // Absurd layer count and truncated header are rejected safely.
        header[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = validate_header(
            &header,
            &[layout.clone()],
            1,
            4096,
            &dummy,
            Path::new("crafted.lokipack"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid layer count"), "{err}");
        let err = validate_header(
            &header[..100],
            &[layout],
            1,
            4096,
            &dummy,
            Path::new("crafted.lokipack"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("bad magic/size"), "{err}");
    }
}
