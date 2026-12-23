//! Versioned, checksummed slot KV snapshot format and persistence helpers.
//!
//! # File format (version 1, little-endian)
//!
//! A snapshot file is a fixed 80-byte header followed by a compact payload
//! containing only the KV rows for the cached token prefix (`0..tokens`):
//!
//! ```text
//! offset size field
//!      0    8 magic = "LOKI-KV1"
//!      8    4 format version (1)
//!     12    1 backend kind (0 = CPU, 1 = GPU, 2 = hybrid)
//!     13    1 KV type (0 = f16, 1 = int8)
//!     14    2 reserved (0)
//!     16    8 model/layout fingerprint (FNV-1a 64)
//!     24    4 n_layer
//!     28    4 cpu_layers (leading layers using CPU scale semantics; n_layer
//!            for CPU, 0 for GPU, hybrid CPU-prefix count)
//!     32    4 source KV capacity (tokens)
//!     36    4 tokens (cached prefix length)
//!     40    4 n_head
//!     44    4 n_head_kv
//!     48    4 key_len
//!     52    4 value_len
//!     56    4 n_embd
//!     60    4 reserved (0)
//!     64    8 payload_len (bytes: 4*tokens token ids + KV rows)
//!     72    8 checksum: FNV-1a 64 over this 80-byte header with the checksum
//!            field zeroed, followed by the payload bytes
//! ```
//!
//! The payload starts with the cached prompt token ids (`tokens` little-endian
//! `u32` values) followed by the KV rows, stored layer by layer for model
//! layers `0..n_layer`:
//!
//! * **f16**: `[K rows][V rows]`, where K rows are `tokens * kv_dim` f16 values
//!   and V rows are `tokens * v_dim` f16 values, serialized little-endian in
//!   logical `[pos][kv_head][head_dim]` order.
//! * **int8**: `[K rows][V rows][K scales][V scales]`, where K/V rows are one
//!   signed byte per value in `[pos][kv_head][head_dim]` order and the scales
//!   are `tokens * n_head_kv` little-endian f32 values in `[kv_head][pos]`
//!   order. Scale values are preserved verbatim for the recorded backend:
//!   CPU layers store `max_abs / 127` (dequantization scale), while GPU layers
//!   store `max_abs` (matching the GPU shaders). Restores therefore require
//!   the same backend kind and CPU/GPU layer split.
//!
//! `kv_dim = n_head_kv * key_len`, `v_dim = n_head_kv * value_len`. F16 payload
//! bytes are identical for CPU and GPU storage; int8 payloads retain each
//! backend's scale semantics and are restored only into the same backend
//! layout. Snapshots are validated against the engine's model fingerprint,
//! KV type, dimensions, backend/layer split, token count and capacity before
//! any KV data is uploaded or copied.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use loki_gguf::{GgufFile, Value};
use serde::{Deserialize, Serialize};

use crate::config::{KvCacheType, ModelConfig};
use crate::EngineError;

/// Snapshot file magic (8 bytes).
pub(crate) const MAGIC: &[u8; 8] = b"LOKI-KV1";
/// Current snapshot format version.
pub(crate) const FORMAT_VERSION: u32 = 1;
/// Fixed snapshot header length in bytes.
pub(crate) const HEADER_LEN: usize = 80;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const FILE_CHECKSUM_OFFSET: usize = 72;

/// Backend family recorded in a snapshot header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotBackend {
    Cpu = 0,
    Gpu = 1,
    Hybrid = 2,
}

impl SnapshotBackend {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Cpu),
            1 => Some(Self::Gpu),
            2 => Some(Self::Hybrid),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Metadata returned by slot snapshot save/restore operations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSnapshotInfo {
    pub tokens: usize,
    pub capacity: usize,
    pub layers: usize,
    pub kv_type: String,
    pub backend: String,
    /// Total snapshot file size in bytes (header + payload).
    pub bytes: u64,
    /// Payload bytes in the snapshot file: the cached token-id table (`4 * tokens` bytes)
    /// followed by the KV rows. Equal to `bytes - 80` and to `header.payload_len`.
    pub payload_bytes: u64,
}

/// Parsed snapshot header with validated structural fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SnapshotHeader {
    pub backend: SnapshotBackend,
    pub kv_type: KvCacheType,
    pub fingerprint: u64,
    pub n_layer: u32,
    pub cpu_layers: u32,
    pub capacity: u32,
    pub tokens: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub key_len: u32,
    pub value_len: u32,
    pub n_embd: u32,
    pub payload_len: u64,
    pub checksum: u64,
}

impl SnapshotHeader {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        backend: SnapshotBackend,
        kv_type: KvCacheType,
        fingerprint: u64,
        cfg: &ModelConfig,
        cpu_layers: usize,
        capacity: usize,
        tokens: usize,
        payload_len: u64,
    ) -> Result<Self, EngineError> {
        let narrow = |value: usize, what: &str| -> Result<u32, EngineError> {
            u32::try_from(value)
                .map_err(|_| EngineError::InvalidSnapshot(format!("{what} {value} exceeds u32")))
        };
        Ok(Self {
            backend,
            kv_type,
            fingerprint,
            n_layer: narrow(cfg.n_layer, "n_layer")?,
            cpu_layers: narrow(cpu_layers, "cpu_layers")?,
            capacity: narrow(capacity, "capacity")?,
            tokens: narrow(tokens, "token count")?,
            n_head: narrow(cfg.n_head, "n_head")?,
            n_head_kv: narrow(cfg.n_head_kv, "n_head_kv")?,
            key_len: narrow(cfg.key_len, "key_len")?,
            value_len: narrow(cfg.value_len, "value_len")?,
            n_embd: narrow(cfg.n_embd, "n_embd")?,
            payload_len,
            checksum: 0,
        })
    }

    pub(crate) fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0..8].copy_from_slice(MAGIC);
        out[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        out[12] = self.backend.as_u8();
        out[13] = match self.kv_type {
            KvCacheType::F16 => 0,
            KvCacheType::Int8 => 1,
            KvCacheType::F32 => 2,
        };
        out[16..24].copy_from_slice(&self.fingerprint.to_le_bytes());
        out[24..28].copy_from_slice(&self.n_layer.to_le_bytes());
        out[28..32].copy_from_slice(&self.cpu_layers.to_le_bytes());
        out[32..36].copy_from_slice(&self.capacity.to_le_bytes());
        out[36..40].copy_from_slice(&self.tokens.to_le_bytes());
        out[40..44].copy_from_slice(&self.n_head.to_le_bytes());
        out[44..48].copy_from_slice(&self.n_head_kv.to_le_bytes());
        out[48..52].copy_from_slice(&self.key_len.to_le_bytes());
        out[52..56].copy_from_slice(&self.value_len.to_le_bytes());
        out[56..60].copy_from_slice(&self.n_embd.to_le_bytes());
        // payload_len is u64 at 64..72; write the full value.
        out[64..72].copy_from_slice(&self.payload_len.to_le_bytes());
        out[FILE_CHECKSUM_OFFSET..FILE_CHECKSUM_OFFSET + 8]
            .copy_from_slice(&self.checksum.to_le_bytes());
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, EngineError> {
        if bytes.len() < HEADER_LEN {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot header is truncated ({} of {HEADER_LEN} bytes)",
                bytes.len()
            )));
        }
        if &bytes[0..8] != MAGIC {
            return Err(EngineError::InvalidSnapshot(
                "not a Loki KV snapshot (bad magic)".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(EngineError::InvalidSnapshot(format!(
                "unsupported snapshot format version {version} (expected {FORMAT_VERSION})"
            )));
        }
        let backend = SnapshotBackend::from_u8(bytes[12]).ok_or_else(|| {
            EngineError::InvalidSnapshot(format!("invalid snapshot backend kind {}", bytes[12]))
        })?;
        let kv_type = match bytes[13] {
            0 => KvCacheType::F16,
            1 => KvCacheType::Int8,
            2 => KvCacheType::F32,
            other => {
                return Err(EngineError::InvalidSnapshot(format!(
                    "invalid snapshot KV type {other}"
                )))
            }
        };
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let u64_at = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        let header = Self {
            backend,
            kv_type,
            fingerprint: u64_at(16),
            n_layer: u32_at(24),
            cpu_layers: u32_at(28),
            capacity: u32_at(32),
            tokens: u32_at(36),
            n_head: u32_at(40),
            n_head_kv: u32_at(44),
            key_len: u32_at(48),
            value_len: u32_at(52),
            n_embd: u32_at(56),
            payload_len: u64_at(64),
            checksum: u64_at(FILE_CHECKSUM_OFFSET),
        };
        header.validate_basic()?;
        Ok(header)
    }

    fn validate_basic(&self) -> Result<(), EngineError> {
        if self.n_layer == 0
            || self.n_head == 0
            || self.n_head_kv == 0
            || self.key_len == 0
            || self.value_len == 0
            || self.n_embd == 0
        {
            return Err(EngineError::InvalidSnapshot(
                "snapshot header contains zero model dimensions".into(),
            ));
        }
        if self.cpu_layers > self.n_layer {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot cpu_layers {} exceeds n_layer {}",
                self.cpu_layers, self.n_layer
            )));
        }
        if self.capacity == 0 {
            return Err(EngineError::InvalidSnapshot(
                "snapshot header has zero capacity".into(),
            ));
        }
        if self.tokens == 0 {
            return Err(EngineError::InvalidSnapshot(
                "snapshot contains no cached tokens".into(),
            ));
        }
        if self.tokens > self.capacity {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot token count {} exceeds its capacity {}",
                self.tokens, self.capacity
            )));
        }
        let kv_bytes = payload_bytes_dims(
            self.n_layer as usize,
            self.n_head_kv as usize,
            self.key_len as usize,
            self.value_len as usize,
            self.tokens as usize,
            self.kv_type,
        )
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot payload size overflow".into()))?;
        let expected = (self.tokens as usize)
            .checked_mul(4)
            .and_then(|tok| tok.checked_add(kv_bytes))
            .ok_or_else(|| EngineError::InvalidSnapshot("snapshot payload size overflow".into()))?;
        if expected as u64 != self.payload_len {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot payload length {} does not match header dimensions (expected {expected})",
                self.payload_len
            )));
        }
        Ok(())
    }
}

/// Exact canonical payload bytes for one model layer holding `tokens` rows.
pub(crate) fn layer_payload_bytes(
    cfg: &ModelConfig,
    tokens: usize,
    kv_type: KvCacheType,
) -> Option<usize> {
    cfg.kv_cache_bytes(tokens, 1, kv_type)
}

/// Exact canonical payload bytes for all `n_layer` model layers.
pub(crate) fn expected_payload_bytes(
    cfg: &ModelConfig,
    tokens: usize,
    kv_type: KvCacheType,
) -> Option<usize> {
    cfg.kv_cache_bytes(tokens, cfg.n_layer, kv_type)
}

fn payload_bytes_dims(
    n_layer: usize,
    n_head_kv: usize,
    key_len: usize,
    value_len: usize,
    tokens: usize,
    kv_type: KvCacheType,
) -> Option<usize> {
    let k_dim = n_head_kv.checked_mul(key_len)?;
    let v_dim = n_head_kv.checked_mul(value_len)?;
    let mut per_token = k_dim.checked_add(v_dim)?;
    if kv_type == KvCacheType::Int8 {
        per_token = per_token.checked_add(n_head_kv.checked_mul(8)?)?;
    }
    let per_token = per_token.checked_mul(kv_type.value_bytes())?;
    n_layer.checked_mul(tokens)?.checked_mul(per_token)
}

pub(crate) fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    // FNV-1a is inherently serial per byte (each step's multiply depends on the previous
    // step), so the only available speedup is loop-overhead removal: process eight bytes per
    // iteration explicitly, then the tail. Output is bit-identical to the byte-at-a-time loop.
    macro_rules! step {
        ($byte:expr) => {{
            hash ^= $byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }};
    }
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        step!(chunk[0]);
        step!(chunk[1]);
        step!(chunk[2]);
        step!(chunk[3]);
        step!(chunk[4]);
        step!(chunk[5]);
        step!(chunk[6]);
        step!(chunk[7]);
    }
    for &byte in chunks.remainder() {
        step!(byte);
    }
    hash
}

/// FNV-1a 64 checksum over the zeroed-checksum header followed by `parts` in order.
fn snapshot_checksum_parts(header: &SnapshotHeader, parts: &[&[u8]]) -> u64 {
    let mut zeroed = *header;
    zeroed.checksum = 0;
    let hbytes = zeroed.encode();
    let mut hash = fnv1a_update(FNV_OFFSET, &hbytes);
    for part in parts {
        hash = fnv1a_update(hash, part);
    }
    hash
}

fn snapshot_checksum(header: &SnapshotHeader, payload: &[u8]) -> u64 {
    snapshot_checksum_parts(header, &[payload])
}

/// Serialize a complete snapshot file (header + payload) with checksum. Kept as the reference
/// implementation for tests of the streaming [`write_snapshot_parts`] path.
#[cfg(test)]
pub(crate) fn encode_snapshot(
    mut header: SnapshotHeader,
    payload: &[u8],
) -> Result<Vec<u8>, EngineError> {
    if header.payload_len != payload.len() as u64 {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot payload length {} does not match header {}",
            payload.len(),
            header.payload_len
        )));
    }
    header.validate_basic()?;
    header.checksum = snapshot_checksum(&header, payload);
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Parse a snapshot header and verify the file length before reading payload.
pub(crate) struct SnapshotFile {
    pub header: SnapshotHeader,
    pub file_len: u64,
}

fn map_open_error(path: &Path, err: std::io::Error) -> EngineError {
    if err.kind() == std::io::ErrorKind::NotFound {
        EngineError::SnapshotNotFound(format!("snapshot file not found: {}", path.display()))
    } else {
        EngineError::SnapshotIo(format!(
            "failed to open snapshot '{}': {err}",
            path.display()
        ))
    }
}

impl SnapshotFile {
    pub(crate) fn open(path: &Path) -> Result<Self, EngineError> {
        let mut file = File::open(path).map_err(|e| map_open_error(path, e))?;
        let file_len = file
            .metadata()
            .map_err(|e| {
                EngineError::SnapshotIo(format!(
                    "failed to stat snapshot '{}': {e}",
                    path.display()
                ))
            })?
            .len();
        if file_len < HEADER_LEN as u64 {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot file '{}' is truncated ({} bytes, header needs {HEADER_LEN})",
                path.display(),
                file_len
            )));
        }
        let mut header_bytes = [0u8; HEADER_LEN];
        file.read_exact(&mut header_bytes).map_err(|e| {
            EngineError::SnapshotIo(format!(
                "failed to read snapshot header '{}': {e}",
                path.display()
            ))
        })?;
        let header = SnapshotHeader::decode(&header_bytes)?;
        let expected_len = (HEADER_LEN as u64)
            .checked_add(header.payload_len)
            .ok_or_else(|| EngineError::InvalidSnapshot("snapshot file size overflow".into()))?;
        if file_len != expected_len {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot file '{}' has size {} bytes but header requires {expected_len} bytes",
                path.display(),
                file_len
            )));
        }
        Ok(Self { header, file_len })
    }

    /// Read and checksum-verify the payload. The header is re-read to detect
    /// file changes between validation and loading.
    pub(crate) fn read_payload(&self, path: &Path) -> Result<Vec<u8>, EngineError> {
        let mut file = File::open(path).map_err(|e| map_open_error(path, e))?;
        let mut reader = BufReader::new(&mut file);
        let mut header_bytes = [0u8; HEADER_LEN];
        reader.read_exact(&mut header_bytes).map_err(|e| {
            EngineError::SnapshotIo(format!(
                "failed to read snapshot header '{}': {e}",
                path.display()
            ))
        })?;
        let header = SnapshotHeader::decode(&header_bytes)?;
        if header != self.header {
            return Err(EngineError::InvalidSnapshot(
                "snapshot file changed while being loaded".into(),
            ));
        }
        let len = usize::try_from(header.payload_len).map_err(|_| {
            EngineError::InvalidSnapshot(format!(
                "snapshot payload length {} is too large for this platform",
                header.payload_len
            ))
        })?;
        let mut payload = Vec::new();
        payload.try_reserve_exact(len).map_err(|_| {
            EngineError::InvalidSnapshot(format!(
                "snapshot payload of {len} bytes is too large to allocate"
            ))
        })?;
        payload.resize(len, 0u8);
        reader.read_exact(&mut payload).map_err(|e| {
            EngineError::InvalidSnapshot(format!(
                "snapshot file '{}' is truncated while reading payload: {e}",
                path.display()
            ))
        })?;
        let mut extra = [0u8; 1];
        match reader.read(&mut extra) {
            Ok(0) => {}
            Ok(_) => {
                return Err(EngineError::InvalidSnapshot(format!(
                    "snapshot file '{}' has trailing bytes after the payload",
                    path.display()
                )))
            }
            Err(e) => {
                return Err(EngineError::SnapshotIo(format!(
                    "failed to read snapshot '{}': {e}",
                    path.display()
                )))
            }
        }
        let expected_checksum = snapshot_checksum(&header, &payload);
        if expected_checksum != header.checksum {
            return Err(EngineError::InvalidSnapshot(format!(
                "snapshot checksum mismatch in '{}' (file is corrupted)",
                path.display()
            )));
        }
        Ok(payload)
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn io_err(path: &Path, action: &str, err: std::io::Error) -> EngineError {
    EngineError::SnapshotIo(format!("failed to {action} '{}': {err}", path.display()))
}

/// Rename `from` over `to` without ever removing `to` first.
///
/// `std::fs::rename` calls `MoveFileExW(MOVEFILE_REPLACE_EXISTING)` on Windows and `rename(2)`
/// on Unix, so a successful call atomically replaces an existing destination. Windows can
/// report transient sharing/lock violations while another handle briefly has the destination
/// open; those are retried with a short backoff. On final failure the error is returned and the
/// destination (if any) is left untouched.
fn replace_snapshot_file(from: &Path, to: &Path) -> std::io::Result<()> {
    const MAX_ATTEMPTS: u32 = 12;
    let mut delay_ms = 2u64;
    let mut attempt = 0u32;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(err) => {
                attempt += 1;
                if !is_transient_replace_error(&err) || attempt >= MAX_ATTEMPTS {
                    return Err(err);
                }
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                delay_ms = (delay_ms * 2).min(50);
            }
        }
    }
}

fn is_transient_replace_error(err: &std::io::Error) -> bool {
    if err.kind() == std::io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_SHARING_VIOLATION (32) / ERROR_LOCK_VIOLATION (33).
        if matches!(err.raw_os_error(), Some(32) | Some(33)) {
            return true;
        }
    }
    false
}

/// Create a sibling temp file, fill it with `write_body`, `sync_all` it, and atomically replace
/// `path` via [`replace_snapshot_file`]. Parent directories are created if needed. The temp file
/// is removed on any failure and the destination is never deleted before its replacement is in
/// place. Returns the byte count reported by `write_body`.
fn write_temp_and_rename(
    path: &Path,
    write_body: impl FnOnce(&mut File) -> std::io::Result<u64>,
) -> Result<u64, EngineError> {
    let file_name = path.file_name().ok_or_else(|| {
        EngineError::SnapshotIo(format!(
            "snapshot path '{}' has no file name",
            path.display()
        ))
    })?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| io_err(parent, "create snapshot directory", e))?;
    let pid = std::process::id();
    let mut tmp_path = PathBuf::new();
    let mut file = None;
    for _ in 0..16 {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        tmp_path = parent.join(format!(
            ".{}.tmp.{}.{}",
            file_name.to_string_lossy(),
            pid,
            n
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_err(&tmp_path, "create snapshot temp file", e)),
        }
    }
    let mut file = file.ok_or_else(|| {
        EngineError::SnapshotIo(format!(
            "failed to allocate a temporary snapshot file next to '{}'",
            path.display()
        ))
    })?;
    let written = match write_body(&mut file).and_then(|n| file.sync_all().map(|()| n)) {
        Ok(n) => n,
        Err(e) => {
            drop(file);
            let _ = fs::remove_file(&tmp_path);
            return Err(io_err(path, "write snapshot", e));
        }
    };
    drop(file);
    if let Err(e) = replace_snapshot_file(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(io_err(path, "write snapshot", e));
    }
    Ok(written)
}

/// Atomically write snapshot bytes to `path` via a sibling temp file
/// (`write` + `sync_all` + rename). Parent directories are created if needed.
#[cfg(test)]
pub(crate) fn write_snapshot_file(path: &Path, bytes: &[u8]) -> Result<(), EngineError> {
    write_temp_and_rename(path, |file| {
        file.write_all(bytes)?;
        Ok(bytes.len() as u64)
    })?;
    Ok(())
}

/// Atomically write `header` + `parts` (payload components) to `path` without first concatenating
/// them into one contiguous file buffer. The total length of `parts` must equal
/// `header.payload_len`; the checksum covers the zeroed-checksum header followed by the parts in
/// order, so the file bytes are identical to `encode_snapshot` on a concatenated payload.
/// Returns the header (with checksum filled in) and the total file length in bytes.
pub(crate) fn write_snapshot_parts(
    path: &Path,
    mut header: SnapshotHeader,
    parts: &[&[u8]],
) -> Result<(SnapshotHeader, u64), EngineError> {
    let total_payload = parts
        .iter()
        .try_fold(0u64, |acc, part| acc.checked_add(part.len() as u64))
        .ok_or_else(|| EngineError::InvalidSnapshot("snapshot payload size overflow".into()))?;
    if header.payload_len != total_payload {
        return Err(EngineError::InvalidSnapshot(format!(
            "snapshot payload length {} does not match header {}",
            total_payload, header.payload_len
        )));
    }
    header.validate_basic()?;
    header.checksum = snapshot_checksum_parts(&header, parts);
    let header_bytes = header.encode();
    let file_len = write_temp_and_rename(path, |file| {
        file.write_all(&header_bytes)?;
        for part in parts {
            file.write_all(part)?;
        }
        Ok(HEADER_LEN as u64 + total_payload)
    })?;
    Ok((header, file_len))
}

/// Remove a snapshot file; a missing file is treated as already removed.
pub(crate) fn remove_snapshot_file(path: &Path) -> Result<(), EngineError> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_err(path, "remove snapshot", e)),
    }
}

/// Deterministic auto-persist file path for `(model fingerprint, slot)`.
pub(crate) fn auto_cache_path(dir: &Path, fingerprint: u64, slot: usize) -> PathBuf {
    dir.join(format!("{fingerprint:016x}-slot-{slot}.lokikv"))
}

/// Model/layout fingerprint: FNV-1a 64 over file size, model config, sorted
/// GGUF metadata entries and tensor layout metadata (names, dims, types,
/// offsets/sizes). The path itself is not included so moving a file keeps the
/// same snapshot identity. For a split GGUF, `file_size` is the sum of shard
/// lengths, metadata comes from shard 0 and tensor offsets are per-shard, so
/// opening a different shard or renaming/moving the shard set keeps the same
/// fingerprint as long as the merged metadata/layout and total bytes match.
pub(crate) fn model_fingerprint(gguf: &GgufFile, cfg: &ModelConfig, file_size: u64) -> u64 {
    fn hash_str(hash: &mut u64, s: &str) {
        *hash = fnv1a_update(*hash, &(s.len() as u64).to_le_bytes());
        *hash = fnv1a_update(*hash, s.as_bytes());
    }
    fn hash_u64(hash: &mut u64, v: u64) {
        *hash = fnv1a_update(*hash, &v.to_le_bytes());
    }
    fn hash_value(hash: &mut u64, v: &Value) {
        hash_u64(hash, v.type_id() as u64);
        match v {
            Value::U8(x) => hash_u64(hash, *x as u64),
            Value::I8(x) => hash_u64(hash, *x as u64),
            Value::U16(x) => hash_u64(hash, *x as u64),
            Value::I16(x) => hash_u64(hash, *x as u64),
            Value::U32(x) => hash_u64(hash, *x as u64),
            Value::I32(x) => hash_u64(hash, *x as u64),
            Value::U64(x) => hash_u64(hash, *x),
            Value::I64(x) => hash_u64(hash, *x as u64),
            Value::F32(x) => hash_u64(hash, u64::from(x.to_bits())),
            Value::F64(x) => hash_u64(hash, x.to_bits()),
            Value::Bool(x) => hash_u64(hash, u64::from(*x)),
            Value::String(s) => hash_str(hash, s),
            Value::Array { ty, values } => {
                hash_u64(hash, *ty as u64);
                hash_u64(hash, values.len() as u64);
                for item in values {
                    hash_value(hash, item);
                }
            }
        }
    }

    let mut hash = fnv1a_update(FNV_OFFSET, MAGIC);
    let virtual_view = gguf.is_virtual();
    hash_u64(&mut hash, FORMAT_VERSION as u64);
    hash_u64(&mut hash, file_size);
    hash_str(&mut hash, &cfg.arch);
    // Directory-renamable Hugging Face directories synthesize a virtual GGUF
    // whose display name falls back to the directory basename. Exclude that
    // name (and the corresponding `general.name` metadata entry) from the
    // virtual-view fingerprint so renaming the directory keeps snapshot
    // identity. Contiguous GGUF fingerprints are unchanged.
    if !virtual_view {
        hash_str(&mut hash, &cfg.name);
    }
    for value in [
        cfg.n_vocab,
        cfg.n_embd,
        cfg.n_layer,
        cfg.n_ff,
        cfg.n_head,
        cfg.n_head_kv,
        cfg.key_len,
        cfg.value_len,
        cfg.context_length,
        cfg.rope_dim,
        cfg.n_expert,
        cfg.n_expert_used,
        cfg.n_ff_expert,
    ] {
        hash_u64(&mut hash, value as u64);
    }
    hash_u64(&mut hash, u64::from(cfg.rms_eps.to_bits()));
    hash_u64(&mut hash, u64::from(cfg.rope_freq_base.to_bits()));
    hash_str(&mut hash, &format!("{:?}", cfg.rope_scaling));
    hash_u64(
        &mut hash,
        cfg.logit_scale.map(|v| u64::from(v.to_bits())).unwrap_or(0),
    );
    hash_u64(
        &mut hash,
        cfg.final_logit_softcap
            .map(|v| u64::from(v.to_bits()))
            .unwrap_or(0),
    );
    hash_u64(&mut hash, cfg.file_type.unwrap_or(0) as u64);
    // Snapshots written before these rows were reordered hold unusable keys.
    if cfg.rope_adjacent_pairs {
        hash_str(&mut hash, "rope-adjacent-pairs");
    }

    hash_u64(&mut hash, gguf.metadata().len() as u64);
    for (key, value) in gguf.metadata() {
        if virtual_view && key == "general.name" {
            continue;
        }
        hash_str(&mut hash, key);
        hash_value(&mut hash, value);
    }
    hash_u64(&mut hash, gguf.tensors().len() as u64);
    for t in gguf.tensors() {
        hash_str(&mut hash, &t.name);
        hash_u64(&mut hash, t.dims.len() as u64);
        for &d in &t.dims {
            hash_u64(&mut hash, d);
        }
        hash_str(&mut hash, &format!("{:?}", t.ty));
        hash_u64(&mut hash, t.offset);
        hash_u64(&mut hash, t.numel);
        hash_u64(&mut hash, t.byte_len);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RopeScaling;
    use std::sync::atomic::AtomicUsize;

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "loki-slot-cache-test-{}-{}",
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn test_cfg() -> ModelConfig {
        ModelConfig {
            arch: "llama".into(),
            name: "synthetic".into(),
            n_vocab: 32,
            n_embd: 16,
            n_layer: 2,
            n_ff: 16,
            n_head: 2,
            n_head_kv: 1,
            key_len: 8,
            value_len: 8,
            rms_eps: 1e-5,
            context_length: 32,
            rope_freq_base: 10000.0,
            rope_dim: 8,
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

    fn test_header(kv_type: KvCacheType, tokens: usize) -> SnapshotHeader {
        let cfg = test_cfg();
        let kv_len = expected_payload_bytes(&cfg, tokens, kv_type).unwrap();
        let payload_len = (tokens * 4 + kv_len) as u64;
        SnapshotHeader::new(
            SnapshotBackend::Cpu,
            kv_type,
            0x1234_5678_9abc_def0,
            &cfg,
            cfg.n_layer,
            8,
            tokens,
            payload_len,
        )
        .unwrap()
    }

    #[test]
    fn payload_size_matches_kv_cache_bytes() {
        let cfg = test_cfg();
        for kv_type in [KvCacheType::F16, KvCacheType::Int8] {
            for tokens in [1usize, 3, 8] {
                assert_eq!(
                    expected_payload_bytes(&cfg, tokens, kv_type).unwrap(),
                    cfg.kv_cache_bytes(tokens, cfg.n_layer, kv_type).unwrap()
                );
                assert_eq!(
                    layer_payload_bytes(&cfg, tokens, kv_type).unwrap() * cfg.n_layer,
                    expected_payload_bytes(&cfg, tokens, kv_type).unwrap()
                );
            }
        }
        // Head-major scale counts don't change the size formula.
        assert_eq!(
            layer_payload_bytes(&cfg, 2, KvCacheType::F16).unwrap(),
            (8 + 8) * 2 * 2
        );
        assert_eq!(
            layer_payload_bytes(&cfg, 2, KvCacheType::Int8).unwrap(),
            (8 + 8) * 2 + 1 * 2 * 4 + 1 * 2 * 4
        );
    }

    #[test]
    fn header_roundtrip_and_encode_rejects_bad_payload() {
        let mut header = test_header(KvCacheType::F16, 2);
        let payload_len = header.payload_len as usize;
        let payload = vec![0x5au8; payload_len];
        let file = encode_snapshot(header, &payload).unwrap();
        assert_eq!(file.len(), HEADER_LEN + payload_len);
        let decoded = SnapshotHeader::decode(&file[..HEADER_LEN]).unwrap();
        assert_eq!(decoded.backend, SnapshotBackend::Cpu);
        assert_eq!(decoded.kv_type, KvCacheType::F16);
        assert_eq!(decoded.tokens, 2);
        assert_eq!(decoded.fingerprint, header.fingerprint);
        assert_ne!(decoded.checksum, 0);

        // Mismatched declared payload length is rejected at encode time.
        header.payload_len += 1;
        assert!(matches!(
            encode_snapshot(header, &payload),
            Err(EngineError::InvalidSnapshot(_))
        ));
    }

    #[test]
    fn decode_rejects_bad_magic_version_tokens_and_lengths() {
        let header = test_header(KvCacheType::Int8, 2);
        let payload = vec![0u8; header.payload_len as usize];
        let mut file = encode_snapshot(header, &payload).unwrap();

        let mut bad = file.clone();
        bad[0] ^= 1;
        assert!(matches!(
            SnapshotHeader::decode(&bad[..HEADER_LEN]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        let mut bad = file.clone();
        bad[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            SnapshotHeader::decode(&bad[..HEADER_LEN]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // tokens > capacity
        let mut bad = file.clone();
        bad[36..40].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            SnapshotHeader::decode(&bad[..HEADER_LEN]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // tokens = 0
        let mut bad = file.clone();
        bad[36..40].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            SnapshotHeader::decode(&bad[..HEADER_LEN]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // payload_len doesn't match dims/tokens formula
        let mut bad = file.clone();
        let wrong = (header.payload_len + 4).to_le_bytes();
        bad[64..72].copy_from_slice(&wrong);
        assert!(matches!(
            SnapshotHeader::decode(&bad[..HEADER_LEN]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // truncated header
        assert!(matches!(
            SnapshotHeader::decode(&file[..HEADER_LEN - 1]),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // Sanity: original still decodes.
        file.truncate(HEADER_LEN);
        assert!(SnapshotHeader::decode(&file).is_ok());
    }

    #[test]
    fn file_roundtrip_checksum_and_truncation_errors() {
        let header = test_header(KvCacheType::Int8, 3);
        let payload: Vec<u8> = (0..header.payload_len as usize)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let bytes = encode_snapshot(header, &payload).unwrap();
        let path = temp_path("slot.lokikv");

        // Missing file is reported distinctly.
        assert!(matches!(
            SnapshotFile::open(&path),
            Err(EngineError::SnapshotNotFound(_))
        ));

        write_snapshot_file(&path, &bytes).unwrap();
        let sf = SnapshotFile::open(&path).unwrap();
        let mut expected_header = header;
        expected_header.checksum = sf.header.checksum;
        assert_ne!(sf.header.checksum, 0);
        assert_eq!(sf.header, expected_header);
        assert_eq!(sf.file_len, bytes.len() as u64);
        let loaded = sf.read_payload(&path).unwrap();
        assert_eq!(loaded, payload);

        // Atomic overwrite replaces an existing file.
        let mut bytes2 = bytes.clone();
        bytes2[HEADER_LEN] ^= 0xff;
        let mut header2 = header;
        header2.checksum = snapshot_checksum(&header2, &bytes2[HEADER_LEN..]);
        bytes2[..HEADER_LEN].copy_from_slice(&header2.encode());
        write_snapshot_file(&path, &bytes2).unwrap();
        let loaded = SnapshotFile::open(&path)
            .unwrap()
            .read_payload(&path)
            .unwrap();
        assert_eq!(loaded, &bytes2[HEADER_LEN..]);

        // Corrupted payload fails checksum validation.
        let mut corrupt = bytes2.clone();
        *corrupt.last_mut().unwrap() ^= 0x01;
        fs::write(&path, &corrupt).unwrap();
        let err = SnapshotFile::open(&path)
            .unwrap()
            .read_payload(&path)
            .unwrap_err();
        assert!(matches!(err, EngineError::InvalidSnapshot(_)));
        assert!(err.to_string().contains("checksum"));

        // Corrupted header field (capacity) also fails checksum validation.
        let mut corrupt_header = bytes2.clone();
        corrupt_header[32] ^= 0x01;
        fs::write(&path, &corrupt_header).unwrap();
        let err = SnapshotFile::open(&path)
            .unwrap()
            .read_payload(&path)
            .unwrap_err();
        assert!(matches!(err, EngineError::InvalidSnapshot(_)));

        // Truncated payload is rejected by file-length validation.
        fs::write(&path, &bytes2[..bytes2.len() - 1]).unwrap();
        assert!(matches!(
            SnapshotFile::open(&path),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // Trailing bytes are rejected.
        let mut extra = bytes2.clone();
        extra.push(0);
        fs::write(&path, &extra).unwrap();
        assert!(matches!(
            SnapshotFile::open(&path),
            Err(EngineError::InvalidSnapshot(_))
        ));

        // Too-short file is rejected without panicking.
        fs::write(&path, b"short").unwrap();
        assert!(matches!(
            SnapshotFile::open(&path),
            Err(EngineError::InvalidSnapshot(_))
        ));

        fs::write(&path, &bytes2).unwrap();
        remove_snapshot_file(&path).unwrap();
        remove_snapshot_file(&path).unwrap();
        let _ = fs::remove_dir(path.parent().unwrap());
    }

    #[test]
    fn fingerprint_is_deterministic_and_sensitive_to_metadata_tensors_and_config() {
        use loki_gguf::{GgmlType, GgufBuilder};

        let mut b = GgufBuilder::new();
        b.add_metadata("general.architecture", Value::String("llama".into()));
        b.add_metadata("general.name", Value::String("a".into()));
        b.add_f32_tensor("w", &[4, 4], GgmlType::F32, &[0.0; 16])
            .unwrap();
        let gguf = GgufFile::from_bytes(b.build().unwrap()).unwrap();
        let cfg = test_cfg();
        let fp1 = model_fingerprint(&gguf, &cfg, 1234);
        let fp2 = model_fingerprint(&gguf, &cfg, 1234);
        assert_eq!(fp1, fp2);
        assert_ne!(fp1, model_fingerprint(&gguf, &cfg, 1235));

        let mut cfg2 = cfg.clone();
        cfg2.n_layer += 1;
        assert_ne!(fp1, model_fingerprint(&gguf, &cfg2, 1234));

        let mut b2 = GgufBuilder::new();
        b2.add_metadata("general.architecture", Value::String("llama".into()));
        b2.add_metadata("general.name", Value::String("b".into()));
        b2.add_f32_tensor("w", &[4, 4], GgmlType::F32, &[0.0; 16])
            .unwrap();
        let gguf2 = GgufFile::from_bytes(b2.build().unwrap()).unwrap();
        assert_ne!(fp1, model_fingerprint(&gguf2, &cfg, 1234));
    }

    #[test]
    fn virtual_fingerprint_ignores_display_name_for_directory_renames() {
        use loki_gguf::{GgmlType, GgufFile, Value, VirtualTensorData, VirtualTensorSpec};

        let make_virtual = |name: &str| {
            let mut metadata = std::collections::BTreeMap::new();
            metadata.insert(
                "general.architecture".to_string(),
                Value::String("llama".into()),
            );
            metadata.insert("general.name".to_string(), Value::String(name.into()));
            metadata.insert(
                "general.source_format".to_string(),
                Value::String("safetensors".into()),
            );
            metadata.insert("llama.block_count".to_string(), Value::U32(2));
            GgufFile::from_virtual(
                Vec::new(),
                metadata,
                vec![VirtualTensorSpec {
                    name: "w".into(),
                    dims: vec![4, 4],
                    ty: GgmlType::F32,
                    data: VirtualTensorData::Owned(vec![0u8; 64]),
                }],
            )
            .unwrap()
        };

        let mut cfg = test_cfg();
        cfg.name = "dir-a".into();
        let a = make_virtual("dir-a");
        let fp_a = model_fingerprint(&a, &cfg, 1234);
        // Same weights/config under a renamed directory (different display name).
        cfg.name = "dir-b".into();
        let b = make_virtual("dir-b");
        let fp_b = model_fingerprint(&b, &cfg, 1234);
        assert!(a.is_virtual() && b.is_virtual());
        assert_eq!(
            fp_a, fp_b,
            "renaming the HF directory must not change the fingerprint"
        );
        assert_eq!(
            fp_a,
            model_fingerprint(&a, &cfg, 1234),
            "virtual fingerprint stays deterministic"
        );

        // Other virtual-view identity inputs remain part of the fingerprint.
        assert_ne!(fp_a, model_fingerprint(&a, &cfg, 1235));
        let mut cfg_changed = cfg.clone();
        cfg_changed.n_layer += 1;
        assert_ne!(fp_a, model_fingerprint(&a, &cfg_changed, 1234));
        let other = make_virtual("dir-b");
        // Missing/modified metadata is not ignored for virtual views.
        let mut metadata_diff = std::collections::BTreeMap::new();
        metadata_diff.insert(
            "general.architecture".to_string(),
            Value::String("llama".into()),
        );
        metadata_diff.insert("general.name".to_string(), Value::String("dir-b".into()));
        metadata_diff.insert(
            "general.source_format".to_string(),
            Value::String("safetensors".into()),
        );
        metadata_diff.insert("llama.block_count".to_string(), Value::U32(3));
        let c = GgufFile::from_virtual(
            Vec::new(),
            metadata_diff,
            vec![VirtualTensorSpec {
                name: "w".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: VirtualTensorData::Owned(vec![0u8; 64]),
            }],
        )
        .unwrap();
        assert_ne!(
            model_fingerprint(&other, &cfg, 1234),
            model_fingerprint(&c, &cfg, 1234)
        );
    }

    #[test]
    fn fnv1a_unrolled_matches_bytewise_reference_and_test_vectors() {
        let reference = |mut hash: u64, bytes: &[u8]| {
            for &b in bytes {
                hash ^= b as u64;
                hash = hash.wrapping_mul(FNV_PRIME);
            }
            hash
        };
        let mut state = 0x1234_5678_9abc_def0u64;
        for len in 0..=257usize {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 73 + 19) as u8).collect();
            let ours = fnv1a_update(state, &bytes);
            assert_eq!(ours, reference(state, &bytes), "len {len}");
            assert_eq!(
                fnv1a_update(state, &bytes),
                fnv1a_update(fnv1a_update(state, &bytes[..len / 2]), &bytes[len / 2..]),
                "incremental update must match one-shot for len {len}"
            );
            state = ours;
        }
        // Published FNV-1a 64 test vectors (format/checksum compatibility).
        assert_eq!(fnv1a_update(FNV_OFFSET, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_update(FNV_OFFSET, b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_update(FNV_OFFSET, b"foobar"), 0x8594_4171_f739_67e8);
    }

    fn parts_for(header: SnapshotHeader, salt: u8) -> (Vec<u8>, Vec<u8>) {
        let tokens_len = header.tokens as usize * 4;
        let tok: Vec<u8> = (0..tokens_len)
            .map(|i| (i as u8).wrapping_mul(29).wrapping_add(salt))
            .collect();
        let kv: Vec<u8> = (0..(header.payload_len as usize - tokens_len))
            .map(|i| (i as u8).wrapping_mul(53).wrapping_add(salt ^ 0x5a))
            .collect();
        (tok, kv)
    }

    #[test]
    fn write_snapshot_parts_matches_encode_and_replaces_existing_atomically() {
        let path = temp_path("parts.lokikv");
        let header_a = test_header(KvCacheType::F16, 2);
        let header_b = test_header(KvCacheType::Int8, 5);
        // Write three snapshots to the same path (A, B, A) so every write after the first
        // atomically replaces an existing destination on Windows and Unix.
        for (i, header) in [header_a, header_b, header_a].into_iter().enumerate() {
            let (tok, kv) = parts_for(header, i as u8);
            let mut payload = tok.clone();
            payload.extend_from_slice(&kv);
            let reference = encode_snapshot(header, &payload).unwrap();

            // Stream the KV bytes as two extra segments; the file must be byte-identical to the
            // contiguous reference encoding.
            let third = kv.len() / 3;
            let (k0, k1) = kv.split_at(third);
            let (written_header, file_len) =
                write_snapshot_parts(&path, header, &[&tok, k0, k1]).unwrap();
            assert_eq!(file_len as usize, reference.len());
            assert_eq!(fs::read(&path).unwrap(), reference, "iteration {i}");
            let sf = SnapshotFile::open(&path).unwrap();
            assert_eq!(sf.header, written_header);
            assert_eq!(sf.file_len, reference.len() as u64);
            assert_eq!(sf.read_payload(&path).unwrap(), payload);
        }

        // Mismatched payload length is rejected before touching the file.
        let before = fs::read(&path).unwrap();
        let err = write_snapshot_parts(&path, header_a, &[&[0u8; 4]]).unwrap_err();
        assert!(matches!(err, EngineError::InvalidSnapshot(_)));
        assert_eq!(fs::read(&path).unwrap(), before);

        // Repeated overwrites (as in autosave) leave no temp files and never remove the target.
        for i in 0..25u8 {
            let (tok, kv) = parts_for(header_b, i);
            write_snapshot_parts(&path, header_b, &[&tok, &kv]).unwrap();
            assert!(SnapshotFile::open(&path).is_ok());
        }
        let leftovers: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn concurrent_writers_and_readers_never_observe_missing_or_partial_snapshot() {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Barrier};

        let path = temp_path("concurrent.lokikv");
        // Two complete, valid snapshot variants with different payloads and token counts.
        let variants: Vec<(SnapshotHeader, Vec<u8>, Vec<u8>, Vec<u8>)> =
            [(8usize, 0x11u8), (5usize, 0x42u8)]
                .into_iter()
                .map(|(tokens, salt)| {
                    let header = test_header(KvCacheType::Int8, tokens);
                    let (tok, kv) = parts_for(header, salt);
                    let mut payload = tok.clone();
                    payload.extend_from_slice(&kv);
                    let file = encode_snapshot(header, &payload).unwrap();
                    (header, tok, kv, file)
                })
                .collect();
        let valid_files: Vec<Vec<u8>> = variants.iter().map(|v| v.3.clone()).collect();
        // The destination must exist before readers start: after that it may only ever be
        // replaced atomically, never missing or partial.
        write_snapshot_file(&path, &valid_files[0]).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(4));
        let mut writers = Vec::new();
        for writer in 0..2usize {
            let path = path.clone();
            let start = Arc::clone(&start);
            let variants = variants.clone();
            writers.push(std::thread::spawn(move || {
                start.wait();
                for round in 0..40usize {
                    let (header, tok, kv, _) = &variants[(round + writer) % variants.len()];
                    write_snapshot_parts(&path, *header, &[tok, kv]).unwrap();
                }
            }));
        }
        let mut readers = Vec::new();
        for _ in 0..2usize {
            let path = path.clone();
            let stop = Arc::clone(&stop);
            let start = Arc::clone(&start);
            let valid_files = valid_files.clone();
            readers.push(std::thread::spawn(move || {
                start.wait();
                let mut observations = 0usize;
                while !stop.load(Ordering::Relaxed) || observations == 0 {
                    // Single atomic read of the path as an external reader would do.
                    let bytes = match fs::read(&path) {
                        Ok(b) => b,
                        Err(e) => panic!("reader observed missing/unreadable snapshot: {e}"),
                    };
                    assert!(
                        valid_files.contains(&bytes),
                        "reader observed partial or torn snapshot ({} bytes)",
                        bytes.len()
                    );
                    observations += 1;
                }
                assert!(observations > 0);
            }));
        }
        for w in writers {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
        // Final state is a complete valid snapshot that passes the normal loader + checksum.
        let sf = SnapshotFile::open(&path).unwrap();
        let payload = sf.read_payload(&path).unwrap();
        assert_eq!(payload.len() as u64, sf.header.payload_len);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn split_gguf_fingerprint_is_stable_across_shard_path_and_rename() {
        use loki_gguf::{GgmlType, GgufBuilder, GgufFile, Value};

        fn write_split(dir: &Path, prefix: &str) -> (PathBuf, PathBuf) {
            fs::create_dir_all(dir).unwrap();
            let shards: [(&str, &[u64], Vec<u8>); 3] = [
                ("a", &[4], vec![1u8; 16]),
                ("b", &[2, 2], vec![2u8; 16]),
                ("c", &[8], vec![3u8; 32]),
            ];
            let mut paths = Vec::new();
            for (i, (name, dims, bytes)) in shards.iter().enumerate() {
                let mut b = GgufBuilder::new();
                if i == 0 {
                    b.add_metadata("general.architecture", Value::String("llama".into()));
                    b.add_metadata("general.name", Value::String("split-model".into()));
                    b.add_metadata("llama.block_count", Value::U32(2));
                }
                b.add_metadata("split.no", Value::U32(i as u32));
                b.add_metadata("split.count", Value::U32(3));
                b.add_metadata("split.tensors.count", Value::U64(3));
                b.add_tensor(*name, dims, GgmlType::F32, bytes.clone());
                let path = dir.join(format!("{prefix}-{:05}-of-00003.gguf", i + 1));
                fs::write(&path, b.build().unwrap()).unwrap();
                paths.push(path);
            }
            (paths[0].clone(), paths[1].clone())
        }

        let root = std::env::temp_dir().join(format!(
            "loki-slot-split-fp-{}-{}",
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let (a1, a2) = write_split(&root.join("model-a"), "split-model");
        let (b1, _) = write_split(&root.join("renamed-dir"), "renamed-prefix");

        let mut cfg = test_cfg();
        cfg.name = "split-model".into();
        let g1 = GgufFile::open(&a1).unwrap();
        let g2 = GgufFile::open(&a2).unwrap();
        let g3 = GgufFile::open(&b1).unwrap();
        assert!(g1.is_sharded() && g2.is_sharded() && g3.is_sharded());
        let file_len = g1.file_len();
        let fp1 = model_fingerprint(&g1, &cfg, file_len);
        // Opening a different shard of the same model or renaming the shard
        // directory/prefix preserves the fingerprint: it hashes merged metadata,
        // tensor layout and total shard bytes, never file paths.
        assert_eq!(fp1, model_fingerprint(&g2, &cfg, file_len));
        assert_eq!(fp1, model_fingerprint(&g3, &cfg, file_len));
        assert_eq!(fp1, model_fingerprint(&g1, &cfg, file_len));
        assert_ne!(fp1, model_fingerprint(&g1, &cfg, file_len + 1));
        let mut cfg_changed = cfg.clone();
        cfg_changed.n_layer += 1;
        assert_ne!(fp1, model_fingerprint(&g1, &cfg_changed, file_len));
        // A different shard layout (different per-tensor offsets/sizes) changes it.
        fs::create_dir_all(root.join("altered")).unwrap();
        let mut b0 = GgufBuilder::new();
        b0.add_metadata("general.architecture", Value::String("llama".into()));
        b0.add_metadata("general.name", Value::String("split-model".into()));
        b0.add_metadata("llama.block_count", Value::U32(2));
        b0.add_metadata("split.no", Value::U32(0));
        b0.add_metadata("split.count", Value::U32(3));
        b0.add_metadata("split.tensors.count", Value::U64(3));
        // Two tensors in shard 0 instead of one.
        b0.add_tensor("a", &[4], GgmlType::F32, vec![1u8; 16]);
        b0.add_tensor("b", &[2, 2], GgmlType::F32, vec![2u8; 16]);
        fs::write(
            root.join("altered/split-model-00001-of-00003.gguf"),
            b0.build().unwrap(),
        )
        .unwrap();
        for i in 1..3 {
            let mut b = GgufBuilder::new();
            b.add_metadata("split.no", Value::U32(i));
            b.add_metadata("split.count", Value::U32(3));
            b.add_metadata("split.tensors.count", Value::U64(3));
            if i == 1 {
                b.add_tensor("c", &[8], GgmlType::F32, vec![3u8; 32]);
            }
            fs::write(
                root.join(format!("altered/split-model-{:05}-of-00003.gguf", i + 1)),
                b.build().unwrap(),
            )
            .unwrap();
        }
        let altered = GgufFile::open(root.join("altered/split-model-00001-of-00003.gguf")).unwrap();
        assert_ne!(fp1, model_fingerprint(&altered, &cfg, altered.file_len()));

        let _ = fs::remove_dir_all(&root);
    }
}
