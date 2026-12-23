//! Engram n-gram table access with an optional hot-row raw-byte cache.
//!
//! The 768M-row IQ4_NL table lives in a separate companion mmap; rows are read
//! as zero-copy slices and dequantized to f32 on lookup. A configurable hot-row
//! cache stores raw 144-byte rows (seeded hottest-first from the companion's
//! `NFNGHOT1` profile and filled on demand up to a byte budget).

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use loki_formats::engram_companion::{read_hot_profile_prefix, HotProfileInfo};
use loki_gguf::quant::dequantize_row;
use loki_gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

use crate::deepseek_v41::config::DeepSeekV41Config;
use crate::EngineError;

pub const TABLE_TENSOR: &str = "engram_table.weight";

struct RowCache {
    capacity_rows: usize,
    row_bytes: usize,
    /// Row id -> slot index in `data` (`map.len() <= capacity_rows <= u32::MAX`).
    map: HashMap<u32, u32>,
    /// Packed raw rows (`capacity_rows`-bounded slots).
    data: Vec<u8>,
    order: VecDeque<u32>,
    seeded_rows: usize,
}

/// Convert a byte budget into a row capacity bounded by the table row count
/// and by `u32::MAX` (slot indices are stored as `u32`).
fn cache_capacity_rows(cache_bytes: u64, row_bytes: usize, rows: usize) -> usize {
    if row_bytes == 0 {
        return 0;
    }
    let by_bytes = cache_bytes / row_bytes as u64;
    let clamped = by_bytes.min(u32::MAX as u64).min(rows as u64);
    usize::try_from(clamped).unwrap_or(0)
}

impl RowCache {
    fn new(capacity_rows: usize, row_bytes: usize) -> Result<Self, EngineError> {
        let capacity_rows = capacity_rows.min(u32::MAX as usize);
        let reserve_bytes = capacity_rows.checked_mul(row_bytes).ok_or_else(|| {
            EngineError::Inference("deepseek_v41 engram cache capacity overflows usize".into())
        })?;
        let mut data = Vec::new();
        if reserve_bytes > 0 {
            data.try_reserve_exact(reserve_bytes).map_err(|e| {
                EngineError::Inference(format!(
                    "deepseek_v41 engram hot-row cache could not reserve {reserve_bytes} bytes for {capacity_rows} rows: {e}"
                ))
            })?;
        }
        Ok(Self {
            capacity_rows,
            row_bytes,
            map: HashMap::new(),
            data,
            order: VecDeque::new(),
            seeded_rows: 0,
        })
    }

    fn get(&self, id: u32) -> Option<&[u8]> {
        let slot = *self.map.get(&id)? as usize;
        let start = slot * self.row_bytes;
        self.data.get(start..start + self.row_bytes)
    }

    fn insert(&mut self, id: u32, bytes: &[u8]) {
        if self.capacity_rows == 0 || self.row_bytes == 0 || self.map.contains_key(&id) {
            return;
        }
        let slot = if self.map.len() < self.capacity_rows {
            let slot = self.map.len() as u32;
            self.data.extend_from_slice(bytes);
            slot
        } else {
            let Some(old) = self.order.pop_front() else {
                return;
            };
            let Some(slot) = self.map.remove(&old) else {
                return;
            };
            let start = slot as usize * self.row_bytes;
            self.data[start..start + self.row_bytes].copy_from_slice(bytes);
            slot
        };
        self.map.insert(id, slot);
        self.order.push_back(id);
    }
}

/// Read-only view over the companion Engram table with a shared hot-row cache.
pub struct EngramTable {
    gguf: Arc<GgufFile>,
    rows: u64,
    row_bytes: usize,
    ty: GgmlType,
    head_dim: usize,
    cache: Mutex<RowCache>,
    hits: AtomicU64,
    misses: AtomicU64,
}

/// Statistics snapshot for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cached_rows: usize,
    pub capacity_rows: usize,
    pub seeded_rows: usize,
}

impl std::fmt::Debug for EngramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramTable")
            .field("rows", &self.rows)
            .field("row_bytes", &self.row_bytes)
            .field("ty", &self.ty)
            .field("head_dim", &self.head_dim)
            .finish()
    }
}

impl EngramTable {
    /// Open the table view from `gguf` and optionally seed the hot-row cache.
    pub fn new(
        gguf: Arc<GgufFile>,
        cfg: &DeepSeekV41Config,
        cache_bytes: u64,
        hot_profile: Option<(&Path, &HotProfileInfo)>,
    ) -> Result<Self, EngineError> {
        let (info, bytes, rows, cols) = gguf
            .matrix(TABLE_TENSOR)
            .map_err(|e| EngineError::Inference(format!("deepseek_v41 engram table: {e}")))?;
        let ty = info.ty;
        let bs = ty.block_size();
        let ts = ty.type_size();
        if cols != cfg.engram_head_dim || cols % bs != 0 {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 engram table has {} columns, expected {} (block-aligned)",
                cols, cfg.engram_head_dim
            )));
        }
        if rows as u64 != cfg.engram_table_rows {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 engram table has {rows} rows, expected {}",
                cfg.engram_table_rows
            )));
        }
        let row_bytes = cols / bs * ts;
        if bytes.len() != rows.saturating_mul(row_bytes) {
            return Err(EngineError::Inference(
                "deepseek_v41 engram table byte length mismatch".into(),
            ));
        }
        // The table lives in a file of its own. Holding only that mapping lets the
        // model file be read without its mapping (see `release_mapping`).
        let table_file = gguf.tensor_backing_range(TABLE_TENSOR).map(|range| range.0);
        let shares_file = gguf.tensors().iter().any(|tensor| {
            tensor.name != TABLE_TENSOR
                && gguf.tensor_backing_range(&tensor.name).map(|range| range.0) == table_file
        });
        let table_gguf = if shares_file {
            Arc::clone(&gguf)
        } else {
            Arc::new(gguf.detached(|tensor| tensor.name == TABLE_TENSOR)?)
        };
        let capacity_rows = cache_capacity_rows(cache_bytes, row_bytes, rows);
        let mut cache = RowCache::new(capacity_rows, row_bytes)?;
        if let Some((path, hp)) = hot_profile {
            if capacity_rows > 0 {
                // Eager seeding is capped: hottest rows are spread uniformly over
                // the table, so faulting millions of pages at load would cost
                // minutes of random reads. The rest of the budget fills lazily on
                // lookups (FIFO eviction once full).
                const MAX_EAGER_HOT_SEED_ROWS: usize = 131_072;
                let want = (hp.count as usize)
                    .min(capacity_rows)
                    .min(MAX_EAGER_HOT_SEED_ROWS);
                if want > 0 {
                    let ids = read_hot_profile_prefix(path, hp, want).map_err(|e| {
                        EngineError::Inference(format!(
                            "deepseek_v41 engram hot_profile seeding failed: {e}"
                        ))
                    })?;
                    let fetched: Vec<(u32, Vec<u8>)> = ids
                        .par_iter()
                        .filter_map(|&id| {
                            if (id as usize) >= rows {
                                return None;
                            }
                            let start = id as usize * row_bytes;
                            bytes
                                .get(start..start + row_bytes)
                                .map(|row| (id, row.to_vec()))
                        })
                        .collect();
                    cache.data.reserve(fetched.len().saturating_mul(row_bytes));
                    for (id, row) in fetched {
                        if cache.map.contains_key(&id) {
                            continue;
                        }
                        let before = cache.map.len();
                        cache.insert(id, &row);
                        if cache.map.len() > before {
                            cache.seeded_rows += 1;
                        }
                    }
                }
            }
        }
        Ok(Self {
            gguf: table_gguf,
            rows: rows as u64,
            row_bytes,
            ty,
            head_dim: cols,
            cache: Mutex::new(cache),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn stats(&self) -> EngramCacheStats {
        let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        EngramCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            cached_rows: cache.map.len(),
            capacity_rows: cache.capacity_rows,
            seeded_rows: cache.seeded_rows,
        }
    }

    /// Dequantize `row_ids.len()` table rows into `out` (f32, row-major).
    pub fn lookup(&self, row_ids: &[u64], out: &mut [f32]) -> Result<(), EngineError> {
        let hd = self.head_dim;
        if out.len() != row_ids.len() * hd {
            return Err(EngineError::Inference(format!(
                "engram lookup output has {} values, expected {}",
                out.len(),
                row_ids.len() * hd
            )));
        }
        let (_, bytes, _, _) = self
            .gguf
            .matrix(TABLE_TENSOR)
            .map_err(|e| EngineError::Inference(format!("deepseek_v41 engram table: {e}")))?;
        let rb = self.row_bytes;
        if let Some(id) = row_ids.iter().find(|&&id| id >= self.rows) {
            return Err(EngineError::Inference(format!(
                "deepseek_v41 engram row id {id} is outside the {}-row table",
                self.rows
            )));
        }
        // Every row once: n-grams repeat within a text.
        let mut places: HashMap<u32, usize> = HashMap::with_capacity(row_ids.len());
        let mut ids: Vec<u32> = Vec::with_capacity(row_ids.len());
        let place_of: Vec<usize> = row_ids
            .iter()
            .map(|&id| {
                *places.entry(id as u32).or_insert_with(|| {
                    ids.push(id as u32);
                    ids.len() - 1
                })
            })
            .collect();
        let mut rows = vec![0u8; ids.len() * rb];
        let mut missing: Vec<(u32, &mut [u8])> = Vec::new();
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        for (&id, row) in ids.iter().zip(rows.chunks_exact_mut(rb)) {
            match cache.get(id) {
                Some(raw) => row.copy_from_slice(raw),
                None => missing.push((id, row)),
            }
        }
        drop(cache);
        let misses = missing.len() as u64;
        let hits = row_ids.len() as u64 - misses;
        // Each of them may have to wait for the disk, which serves many at once.
        missing.par_iter_mut().try_for_each(|(id, row)| {
            let start = *id as usize * rb;
            let found = bytes.get(start..start + rb);
            let found =
                found.ok_or_else(|| EngineError::Inference("engram row out of range".into()))?;
            row.copy_from_slice(found);
            Ok::<_, EngineError>(())
        })?;
        cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.capacity_rows > 0 {
            for (id, row) in &missing {
                cache.insert(*id, row);
            }
        }
        drop(cache);
        drop(missing);
        out.par_chunks_exact_mut(hd)
            .zip(&place_of)
            .with_min_len(64)
            .try_for_each(|(out, &place)| {
                dequantize_row(self.ty, &rows[place * rb..][..rb], out)
            })?;
        if hits > 0 {
            self.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if misses > 0 {
            self.misses.fetch_add(misses, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_capacity_clamps_to_u32_and_table_rows() {
        // 144-byte rows: > 618 GiB would overflow u32 slot counts.
        assert_eq!(cache_capacity_rows(u64::MAX, 144, 768_022_850), 768_022_850);
        assert_eq!(
            cache_capacity_rows((u32::MAX as u64 + 10) * 144, 144, usize::MAX),
            u32::MAX as usize
        );
        // The table row count also bounds the capacity.
        assert_eq!(cache_capacity_rows(1_000_000, 144, 3), 3);
        assert_eq!(cache_capacity_rows(10, 0, 100), 0);
        assert_eq!(cache_capacity_rows(287, 144, 100), 1);
    }

    #[test]
    fn row_cache_evicts_fifo_and_reserves_budget_without_free_list() {
        let mut cache = RowCache::new(2, 4).unwrap();
        cache.insert(1, b"aaaa");
        cache.insert(2, b"bbbb");
        assert_eq!(cache.get(1), Some(&b"aaaa"[..]));
        assert_eq!(cache.get(2), Some(&b"bbbb"[..]));
        cache.insert(3, b"cccc");
        assert_eq!(cache.get(1), None);
        assert_eq!(cache.get(2), Some(&b"bbbb"[..]));
        assert_eq!(cache.get(3), Some(&b"cccc"[..]));
        assert_eq!(cache.map.len(), 2);
        assert_eq!(cache.data.capacity(), 8);
        assert!(cache.data.len() <= 8);
        // Duplicate insert is ignored and does not refresh/evict.
        cache.insert(2, b"zzzz");
        assert_eq!(cache.get(2), Some(&b"bbbb"[..]));
        assert_eq!(cache.order.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
    }
}
